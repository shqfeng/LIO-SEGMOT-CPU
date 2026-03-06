#-*- coding: utf-8 -*-
import os


def split_kitti_tracking_sequence(input_file_path, output_dir):
    """
    将单个 KITTI Tracking 序列文件按帧拆分成多个文件

    Args:
        input_file_path (str): 输入的 KITTI Tracking 序列文件路径
        output_dir (str): 输出目录，存放拆分后的帧文件
    """
    # 确保输出目录存在
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 读取数据文件
    with open(input_file_path, 'r') as file:
        lines = file.readlines()

    # 按帧拆分数据
    frame_data = {}
    for line in lines:
        # 去掉行首尾的空白字符
        line = line.strip()
        if line:  # 如果行不为空
            # 假设每帧数据为一行，第一列为帧号
            parts = line.split(',')
            if len(parts) > 0:
                try:
                    frame_number = int(parts[0])
                    if frame_number not in frame_data:
                        frame_data[frame_number] = []
                    frame_data[frame_number].append(line)
                except ValueError:
                    # 处理无法转换为帧号的情况
                    print(f"Warning: Invalid frame number in line: {line}")

    # 将每帧数据写入单独的文件，文件名格式为六位数字（不足补 0）
    for frame_number, data in frame_data.items():
        # 格式化帧号为六位数字字符串，不足补 0
        frame_number_str = f"{frame_number:06d}"
        output_file_path = os.path.join(output_dir, f"{frame_number_str}.txt")
        with open(output_file_path, 'w') as output_file:
            for line in data:
                output_file.write(line + '\n')
        print(f"Created frame file: {output_file_path}")


def batch_process_kitti_sequences(input_dir, output_root_dir):
    """
    批量处理 KITTI Tracking 多个序列文件（如 0000.txt 到 0020.txt）

    Args:
        input_dir (str): 输入目录，包含多个 KITTI Tracking 序列文件（如 0000.txt 等）
        output_root_dir (str): 输出根目录，每个序列的帧文件将存放在单独的子目录中
    """
    # 遍历输入目录中的所有文件
    for sequence_file in os.listdir(input_dir):
        # 检查是否为 KITTI Tracking 序列文件（假设文件名格式为数字 + .txt）
        if sequence_file.endswith(".txt") and sequence_file[:-4].isdigit():
            # 构造输入文件完整路径
            input_file_path = os.path.join(input_dir, sequence_file)
            # 构造输出目录（例如：output_root_dir/0000/）
            sequence_number = sequence_file[:-4].zfill(4)  # 确保序列号为四位数字
            output_dir = os.path.join(output_root_dir, sequence_number,'data')
            # 处理单个序列文件
            split_kitti_tracking_sequence(input_file_path, output_dir)


if __name__ == "__main__":
    input_dir = "./"  # 替换为包含 KITTI Tracking 序列文件的目录
    output_root_dir = "./"  # 替换为输出根目录

    batch_process_kitti_sequences(input_dir, output_root_dir)
