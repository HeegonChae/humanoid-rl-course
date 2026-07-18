# Humanoid RL Course

[![IsaacSim](https://img.shields.io/badge/IsaacSim-5.1.0-silver.svg)](https://docs.omniverse.nvidia.com/isaacsim/latest/overview.html)
[![Isaac Lab](https://img.shields.io/badge/IsaacLab-2.3.2-silver)](https://isaac-sim.github.io/IsaacLab)
[![License](https://img.shields.io/badge/license-Apache2.0-yellow.svg)](https://opensource.org/license/apache-2-0)


## Overview
**NVIDIA Isaac Sim과 강화학습을 활용한 휴머노이드 보행 제어** 강의의 실습 코드 레포입니다.


## Installation
### 1. Isaac Sim 설치

아래 명령어를 차례대로 실행한다.
```bash
# Conda 가상환경 생성
conda create -n env_humanoid_rl python=3.11
conda activate env_humanoid_rl

# Pip 최신화
pip install --upgrade pip

# Pip를 이용해 Isaac Sim 설치
pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com

# CUDA-enabled PyTorch 설치 (Linux x86_64)
pip install -U torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128

# 정상적으로 설치되었는지 확인
isaacsim
```
정상적으로 설치되었다면 Isaac Sim 시뮬레이터가 켜진다. 터미널에서 `Ctrl+C`를 누르거나 X버튼을 눌러 종료한다.

Isaac Sim을 처음 구동할 경우 의존 extension들을 받아오느라 10분 남짓 시간이 걸릴 수 있다. 한번 extension들을 받아오고 나면 이후 구동은 오래 걸리지 않는다.

첫 구동에선 아래와 같은 NVIDIA Omniverse License 동의 질문이 나오며 `Yes`를 쳐주면 된다.

> By installing or using Isaac Sim, I agree to the terms of NVIDIA OMNIVERSE LICENSE AGREEMENT (EULA) in https://docs.isaacsim.omniverse.nvidia.com/latest/common/NVIDIA_Omniverse_License_Agreement.html
> 
> Do you accept the EULA? (Yes/No): Yes

### 2. Isaac Lab 설치

아래 명령어를 차례대로 실행한다.
```bash
# 설치를 원하는 경로로 이동
cd path-to-isaaclab

# Isaac Lab 레포를 clone
git clone git@github.com:isaac-sim/IsaacLab.git --branch main
cd IsaacLab

# Dependencies 설치
sudo apt install cmake build-essential

# Extensions 설치 (rl_games, rsl_rl, sb3, skrl, robomimic 포함)
./isaaclab.sh --install # or "./isaaclab.sh -i"

# 정상적으로 설치되었는지 확인
./isaaclab.sh -p scripts/tutorials/00_sim/create_empty.py
```

이슈가 있을 경우 공식 [installation guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html)를 참고한다.

### 3. Humanoid RL Course 설치
아래 명령어를 차례대로 실행한다.
```bash
# 본 실습 레포의 경로로 이동
cd humanoid-rl-course

# 가상환경 설정
conda activate env_humanoid_rl
./unitree_rl_lab.sh -i

# Shell을 재시작하여 설정을 완료

# 정상적으로 설치되었는지 확인
./unitree_rl_lab.sh -l
```
설정 후 Task 목록이 정상 출력됨을 확인한다.

## Checkpoints

학습/플레이 시 RSL-RL 체크포인트는 레포 루트 기준 아래 경로에 저장·로드됩니다.

```text
logs/rsl_rl/<experiment_name>/<YYYY-MM-DD_HH-MM-SS>/model_<iter>.pt
```

- `experiment_name`은 task 이름을 소문자로 바꾸고 `-`를 `_`로 치환한 값입니다.
  - `Unitree-G1-29dof-Velocity` → `logs/rsl_rl/unitree_g1_29dof_velocity/`
  - `Unitree-H1-Velocity` → `logs/rsl_rl/unitree_h1_velocity/`
- `--checkpoint` / `--load_run`을 주지 않으면, 해당 experiment 디렉터리에서 **가장 최근 run**의 **가장 최근 `model_*.pt`**를 자동으로 불러옵니다.
- 특정 체크포인트를 지정하려면 예:

```bash
python scripts/rsl_rl/play_terrain.py \
  --task Unitree-G1-29dof-Velocity \
  --terrain slope \
  --checkpoint logs/rsl_rl/unitree_g1_29dof_velocity/2026-02-23_22-32-44/model_47500.pt
```