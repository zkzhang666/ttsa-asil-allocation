"""A synthetic two-task DAG. Run from the repository root with -m."""
from ttsa import TaskPlatform, run_ttsa


def small_platform():
    # The second task consumes the first task's output. Times are in ms.
    tasks = ["sense", "act"]
    nodes = {
        "E1": {"asil": "D", "mem": 8, "lambda": 1e-5},
        "E2": {"asil": "D", "mem": 8, "lambda": 2e-5},
    }
    return TaskPlatform(
        tasks=tasks,
        nodes=nodes,
        req_asil={t: "D" for t in tasks},
        task_mem={t: dict(A=1, B=2, C=3, D=4) for t in tasks},
        dev_cost={t: dict(A=2, B=3, C=6, D=10) for t in tasks},
        base_wcet={
            t: {f"L_{h}": {"E1": w, "E2": w + 1} for h, w in zip("ABCD", [1, 2, 3, 4])}
            for t in tasks
        },
        dag_preds={"sense": [], "act": ["sense"]},
        dag_succs={"sense": {"act": 1.0}, "act": {}},
    )


if __name__ == "__main__":
    result = run_ttsa(small_platform(), r_req=0.99999, rt_req=10.0)
    print("Status:", result["status"])
    if result["status"] == "OK":
        final = result["final"]
        print("Cost:", final["cost"])
        print("Response time (ms):", final["wcrt"])
        print("Reliability:", format(final["reliability"], ".12f"))
    else:
        print("Stopped at:", result["failure_stage"])
