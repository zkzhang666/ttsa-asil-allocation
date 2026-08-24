import os
import subprocess

def generate_task_graph(nodes, acc, ccr, procs, het, shape, output_nodes_name, output_proc_name):
    # 获取当前绝对路径，确保输出文件回到当前文件夹
    current_dir = os.getcwd()
    # utils/ -> dara/ -> asil/ -> dist/
    dist_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "dist")

    # 构造输出文件的绝对路径
    out_nodes_path = os.path.join(current_dir, output_nodes_name)
    out_proc_path = os.path.join(current_dir, output_proc_name)

    # 1. 在 dist 文件夹中写入 args.txt (rtgg 在那里运行)
    args_path = os.path.join(dist_dir, "args.txt")
    with open(args_path, "w") as f:
        f.write(f"{nodes}\n{acc}\n{ccr}\n{procs}\n{het}\n{shape}\n{out_nodes_path}\n{out_proc_path}\n")

    print(f"正在生成任务图: nodes={nodes}, procs={procs}, ccr={ccr}, het={het}, shape={shape}, acc={acc}")

    # 2. 调用二进制程序
    result = subprocess.run(["./rtgg"], cwd=dist_dir)

    if result.returncode == 0:
        print("\n" + "="*50)
        print(f"✅ 生成成功！")
        print(f"节点文件: {out_nodes_path}")
        print(f"处理器文件: {out_proc_path}")
        print("="*50)
        print("\n📊 输出文件列信息解释：")
        print("-" * 30)
        print(f"文件 [{output_nodes_name}] (DAG结构):")
        print("  第1行: 总节点数")
        print("  第2行: 总边数")
        print("  第4行起: [起始节点] [目标节点] [通信开销]")
        print("-" * 30)
        print(f"文件 [{output_proc_name}] (计算开销):")
        print("  第2行: 处理器数量 P")
        print(f"  第4行起: 每个任务在 P 个处理器上的计算开销 (共 {procs} 列)")
        print("="*50)
    else:
        print("❌ 生成失败:")
        print(result.stderr)

if __name__ == "__main__":
    # 示例：生成并保存到当前目录
    generate_task_graph(
        nodes=50,
        acc=20,
        ccr=0.5,
        procs=4,
        het=0.5,
        shape=0.8,
        output_nodes_name="dag_nodes.txt",
        output_proc_name="dag_procs.txt"
    )
