import argparse
import os
from pathlib import Path
import subprocess
import shutil


def delete_ir(path):
    print('Deleting optixir from ' + str(path))

    for spv in path.glob('*.optixir'):
        os.remove(spv)


def build_optix(shader_path, build_type):
    print('Building Optix...')

    for optix in shader_path.glob('*.cu'):
        ir_name = str(optix) + '.optixir'

        cmd = 'nvcc --optix-ir -I"' + os.environ['OPTIX_PATH'] + '"/include -I"' + \
            os.environ['OPTIX_PATH'] + '"/SDK/ -I"' + \
            os.environ['CUDA_PATH'] + \
            '"/include --std=c++20 -Wno-deprecated-gpu-targets -m64 -rdc=true '
        if (build_type == 'Debug'):
            cmd += ' -G '

        cmd += str(optix) + ' -o ' + str(ir_name)

        subprocess.call(cmd)


def move_ir(src, dst):
    print('Move ir to ' + str(dst))

    if not dst.exists():
        os.mkdir(dst)

    for src_ir in src.glob('*.optixir'):
        shutil.move(src_ir, dst)


def main(args):
    local_shader_path = Path(args.source_dir) / 'src'
    delete_ir(local_shader_path)
    build_optix(local_shader_path, args.build_type)

    remote_shader_path = Path(args.output_dir)
    delete_ir(remote_shader_path)
    move_ir(local_shader_path, remote_shader_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('source_dir')
    parser.add_argument('build_type')
    parser.add_argument('output_dir')

    main(parser.parse_args())
