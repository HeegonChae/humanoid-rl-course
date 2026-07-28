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
# 설치를 원하는 경로로 이동 (본 레포 외부에 둘 것)
cd path-to-isaaclab

# Isaac Lab 레포를 clone
git clone https://github.com/isaac-sim/IsaacLab.git --branch v2.3.1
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
# 본 실습 레포의 경로로 이동 (LFS로 USD·체크포인트 포함)
git lfs install
git clone https://github.com/taek-l/humanoid-rl-course.git
cd humanoid-rl-course
git lfs pull

# 가상환경 설정
conda activate env_humanoid_rl
./unitree_rl_lab.sh -i

# Shell을 재시작하여 설정을 완료

# 정상적으로 설치되었는지 확인
./unitree_rl_lab.sh -l
```
설정 후 Task 목록이 정상 출력됨을 확인한다.

## Course Labs (G1 29DoF)

실습은 **Baseline 학습 1회** + **play 옵션만 바꿔가며 A/B 비교**로 진행한다.
기본 타겟 태스크는 `Unitree-G1-29dof-Velocity`이다 (`--task` 생략 가능).

### Checkpoint 로딩

`./unitree_rl_lab.sh -p`에서 `--checkpoint`를 생략하면
`logs/rsl_rl/<experiment_name>/` 아래 **가장 최근 run**과 그 안의 **최신 `model_*.pt`**를 자동으로 찾는다.
특정 ckpt를 쓰려면 `--checkpoint /path/to/model_XXXX.pt`를 지정한다.

### 단계별 실행 명령

| 단계 | 목적 | 명령 |
|------|------|------|
| **1. Baseline 학습** | 평지 전신 PPO 보행 ckpt 확보 | `./unitree_rl_lab.sh -t --task Unitree-G1-29dof-Velocity` |
| **2a. 전신 제어 (대조군)** | 팔 흔들며 자연 보행 | `./unitree_rl_lab.sh -p --num_envs 10 --terrain flat` |
| **2b. 실험1 Leg-Only** | 상체 고정 → 불균형/넘어짐 | `./unitree_rl_lab.sh -p --num_envs 10 --terrain rough --mask_upper_body` |
| **3. 실험2 Push** | 중복 자유도로 균형 복원 | `./unitree_rl_lab.sh -p --num_envs 10 --terrain flat --push_robots` |
| **4a. 실험3 경사** | 완만한 경사에서 전신 보행 강건성 | `./unitree_rl_lab.sh -p --num_envs 10 --terrain slope` |
| **4b. 실험3 험지** | 잔잔한 굴곡에서도 균형 유지 | `./unitree_rl_lab.sh -p --num_envs 10 --terrain rough` |

특정 ckpt를 지정할 때:

```bash
./unitree_rl_lab.sh -p --checkpoint /path/to/model_XXXX.pt --num_envs 100 --mask_upper_body
```

실습 시간 단축용 짧은 학습 예시:

```bash
./unitree_rl_lab.sh -t --task Unitree-G1-29dof-Velocity --max_iterations 2000
```

### play.py 실험 옵션

| 옵션 | 역할 |
|------|------|
| `--num_envs N` | 동시에 띄울 로봇(환경) 개수. play 기본값은 **10**. 학습 때는 보통 수천 개를 병렬로 돌리지만, play에서는 관찰용으로 작게 둔다. |
| `--mask_upper_body` | waist/arm/wrist action을 0으로 마스킹 (Leg-Only) |
| `--push_robots` | 2–3.5초 주기 torso push + **빨간 화살표**로 impulse 방향 시각화 (약 2초) |
| `--terrain` / `--terrain_type` | `flat` \| `slope` \| `rough` (slope/rough는 필드 전체 + 난이도 혼합 타일) |

