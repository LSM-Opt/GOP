import hashlib
import json
import os
import sqlite3
import tempfile
from contextlib import contextmanager
from pathlib import Path


def _encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


class WorkQueue:
    def __init__(self, path: Path):
        self.path = Path(path)

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(
            self.path.resolve().as_uri() + "?mode=rw", uri=True, timeout=60
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self, manifests: dict, cases: list[dict]):
        if not manifests or not cases:
            raise ValueError("A queue requires modes and nonempty cases")
        tasks = next(iter(manifests.values()))["common"]["tasks"]
        if len(set(tasks)) != len(tasks) or any(
            manifest["mode"] != mode or manifest["common"]["tasks"] != tasks
            for mode, manifest in manifests.items()
        ):
            raise ValueError("Queue manifests must identify modes and identical tasks")
        task_order = {task: index for index, task in enumerate(tasks)}
        by_key = {}
        for case in cases:
            key = (case["task"], case["index"])
            if (
                key in by_key
                or key[0] not in task_order
                or type(key[1]) is not int
                or key[1] < 0
                or not isinstance(case["token_ids"], list)
                or not case["token_ids"]
            ):
                raise ValueError(f"Invalid or duplicate queue case: {key}")
            by_key[key] = case
        ordered = sorted(by_key, key=lambda key: (task_order[key[0]], key[1]))
        digest = hashlib.sha256()
        for key in ordered:
            digest.update((_encode(by_key[key]) + "\n").encode())
        metadata = {
            "schema": 1,
            "manifests": manifests,
            "cases_sha256": digest.hexdigest(),
        }

        def check_existing():
            with self._connect() as connection:
                value = connection.execute("SELECT value FROM metadata").fetchone()
                if value is None or json.loads(value[0]) != metadata:
                    raise ValueError("Existing queue metadata or cases differ")

        if self.path.exists():
            check_existing()
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(
            prefix=self.path.name + ".", dir=self.path.parent
        )
        os.close(descriptor)
        try:
            connection = sqlite3.connect(temporary)
            try:
                connection.executescript("""
                    CREATE TABLE metadata(value TEXT NOT NULL);
                    CREATE TABLE cases(
                        case_id INTEGER PRIMARY KEY, task TEXT NOT NULL,
                        sample_index INTEGER NOT NULL, task_order INTEGER NOT NULL,
                        payload TEXT NOT NULL, UNIQUE(task, sample_index));
                    CREATE TABLE jobs(
                        mode TEXT NOT NULL, case_id INTEGER NOT NULL REFERENCES cases,
                        priority INTEGER NOT NULL, status TEXT NOT NULL,
                        worker_id TEXT, error TEXT, result_json TEXT,
                        PRIMARY KEY(mode, case_id));
                    CREATE INDEX pending_jobs ON jobs(mode, status, priority DESC);
                    CREATE TABLE events(
                        mode TEXT NOT NULL, case_id INTEGER NOT NULL,
                        worker_id TEXT, action TEXT NOT NULL, error TEXT,
                        created_at TEXT NOT NULL
                        DEFAULT(strftime('%Y-%m-%dT%H:%M:%fZ','now')));
                """)
                with connection:
                    connection.execute(
                        "INSERT INTO metadata VALUES(?)", (_encode(metadata),)
                    )
                    for case_id, key in enumerate(ordered):
                        case = by_key[key]
                        connection.execute(
                            "INSERT INTO cases VALUES(?,?,?,?,?)",
                            (case_id, *key, task_order[key[0]], _encode(case)),
                        )
                        for mode, manifest in manifests.items():
                            priority = (
                                len(case["token_ids"])
                                + 8 * manifest["common"]["max_new_tokens"][key[0]]
                            )
                            connection.execute(
                                "INSERT INTO jobs VALUES(?,?,?,?,?,?,?)",
                                (
                                    mode,
                                    case_id,
                                    priority,
                                    "pending",
                                    None,
                                    None,
                                    None,
                                ),
                            )
            finally:
                connection.close()
            try:
                os.link(temporary, self.path)
            except FileExistsError:
                check_existing()
            with self._connect() as connection:
                connection.execute("PRAGMA journal_mode=WAL")
        finally:
            os.unlink(temporary)

    def claim(self, mode: str, worker_id: str):
        if not worker_id:
            raise ValueError("worker_id must be nonempty")
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if (
                connection.execute(
                    "SELECT 1 FROM jobs WHERE mode=? LIMIT 1", (mode,)
                ).fetchone()
                is None
            ):
                raise ValueError(f"Unknown queue mode: {mode}")
            row = connection.execute(
                "SELECT cases.case_id, payload FROM jobs JOIN cases USING(case_id) "
                "WHERE mode=? AND status='pending' "
                "ORDER BY priority DESC, task_order, sample_index LIMIT 1",
                (mode,),
            ).fetchone()
            if row is None:
                return None
            connection.execute(
                "UPDATE jobs SET status='running', worker_id=? "
                "WHERE mode=? AND case_id=?",
                (worker_id, mode, row["case_id"]),
            )
            connection.execute(
                "INSERT INTO events(mode,case_id,worker_id,action) "
                "VALUES(?,?,?,'claim')",
                (mode, row["case_id"], worker_id),
            )
            return {**json.loads(row["payload"]), "case_id": row["case_id"]}

    def complete(self, mode: str, case_id: int, worker_id: str, result: dict):
        encoded = _encode(result)
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            changed = connection.execute(
                "UPDATE jobs SET status='done', result_json=? "
                "WHERE mode=? AND case_id=? AND status='running' AND worker_id=?",
                (encoded, mode, case_id, worker_id),
            ).rowcount
            if changed != 1:
                raise ValueError(
                    "Completion requires a running case owned by this worker"
                )
            connection.execute(
                "INSERT INTO events(mode,case_id,worker_id,action) "
                "VALUES(?,?,?,'complete')",
                (mode, case_id, worker_id),
            )

    def release_worker(self, worker_id: str, error: str) -> int:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "INSERT INTO events(mode,case_id,worker_id,action,error) "
                "SELECT mode,case_id,worker_id,'release',? FROM jobs "
                "WHERE worker_id=? AND status='running'",
                (error, worker_id),
            )
            return connection.execute(
                "UPDATE jobs SET status='pending', error=? "
                "WHERE worker_id=? AND status='running'",
                (error, worker_id),
            ).rowcount

    def manifests(self) -> dict:
        with self._connect() as connection:
            return json.loads(
                connection.execute("SELECT value FROM metadata").fetchone()[0]
            )["manifests"]

    def counts(self) -> dict:
        with self._connect() as connection:
            result = {}
            for row in connection.execute(
                "SELECT mode,status,count(*) AS n FROM jobs GROUP BY mode,status"
            ):
                result.setdefault(
                    row["mode"], dict(pending=0, running=0, done=0, total=0)
                )
                result[row["mode"]][row["status"]] = row["n"]
                result[row["mode"]]["total"] += row["n"]
            return result

    def results(self, mode: str) -> list[dict]:
        with self._connect() as connection:
            return [
                {
                    "task": row["task"],
                    "index": row["sample_index"],
                    "result": json.loads(row["result_json"]),
                }
                for row in connection.execute(
                    "SELECT task,sample_index,result_json FROM jobs "
                    "JOIN cases USING(case_id) "
                    "WHERE mode=? AND status='done' ORDER BY task_order,sample_index",
                    (mode,),
                )
            ]
