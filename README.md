# Humanoid RL Course

[![IsaacSim](https://img.shields.io/badge/IsaacSim-5.1.0-silver.svg)](https://docs.omniverse.nvidia.com/isaacsim/latest/overview.html)
[![Isaac Lab](https://img.shields.io/badge/IsaacLab-2.3.2-silver)](https://isaac-sim.github.io/IsaacLab)
[![License](https://img.shields.io/badge/license-Apache2.0-yellow.svg)](https://opensource.org/license/apache-2-0)


## Overview
**NVIDIA Isaac Sim과 강화학습을 활용한 휴머노이드 보행 제어** 강의의 실습 코드 레포입니다.


## Installation

> **⚠️ 이 fork의 Installation 섹션은 아래 PC 환경 기준으로 수정되었습니다.**
> 원본 절차와 달라진 부분은 각 단계에 `[내 PC]` 표시로 적어 두었다.
>
> | 항목 | 내 PC | 비고 |
> |------|-------|------|
> | OS | Ubuntu 22.04.5 (x86_64) | Isaac Sim 5.1 지원 OS |
> | GPU | RTX 5070 Laptop, VRAM 8GB, driver 580 | Blackwell 세대 → CUDA 12.8(cu128) 필수 |
> | RAM | 30GB | 충분 |
> | 디스크 | 여유 약 78GB | Isaac Sim + Isaac Lab + conda로 25~30GB 소모, 사전 정리 권장 |
> | 레포 위치 | `~/rl_ws/src/humanoid-rl-course` | origin = 내 fork, upstream = 원본 |
> | Isaac Lab 위치 | `~/rl_ws/src/IsaacLab` | 레포 외부 (2단계에서 설치) |
> | 공존 환경 | ROS2 Humble (시스템 Python 3.10) | conda `(base)` 자동 활성화 끔, RL 셸은 4단계 절차로 분리 |

### 0. 사전 준비 `[내 PC]`

원본 README는 conda와 git-lfs가 이미 있다고 가정하지만 내 PC에는 둘 다 없었다. 먼저 설치한다.
```bash
# Miniconda 설치 (설치 후 셸 재시작 필요)
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda.sh
bash ~/miniconda.sh -b -p ~/miniconda3
~/miniconda3/bin/conda init bash
# 셸을 재시작한 뒤 `conda --version`으로 확인

# [내 PC] 새 터미널마다 (base)가 자동 활성화되면 python3가 miniconda 것으로 바뀌어
#         ROS2 Humble(시스템 Python 3.10)의 ros2/rclpy/colcon이 깨진다. 반드시 끈다.
conda config --set auto_activate false
# 이후 새 터미널의 프롬프트에 (base)가 없고, `which python3`가 /usr/bin/python3이면 정상

# git-lfs 설치 (USD 모델·체크포인트가 LFS로 관리됨)
sudo apt install git-lfs
```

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
# [내 PC] RTX 5070(Blackwell)은 CUDA 12.8 이상이 필수이므로 cu128 버전을 그대로 쓴다. 바꾸지 말 것.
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
# [내 PC] ~/rl_ws/src/IsaacLab 에 설치한다 (3단계의 ISAACLAB_PATH와 맞춰야 함)
cd ~/rl_ws/src

# Isaac Lab 레포를 clone
git clone https://github.com/isaac-sim/IsaacLab.git --branch v2.3.1
cd IsaacLab

# Dependencies 설치
# [내 PC] cmake, build-essential은 이미 설치되어 있어 생략 가능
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
# [내 PC] 레포는 이미 ~/rl_ws/src/humanoid-rl-course 에 있으므로 clone은 생략하고 LFS 자산만 받는다.
#         새로 받아야 한다면 원본 대신 내 fork(HeegonChae)를 clone한다.
git lfs install
# git clone https://github.com/HeegonChae/humanoid-rl-course.git   # 새로 받을 때만
cd ~/rl_ws/src/humanoid-rl-course
git lfs pull   # USD 모델과 model_*.pt가 129바이트 포인터 파일이면 아직 안 받아진 것

# 가상환경 설정
conda activate env_humanoid_rl
unset PYTHONPATH LD_LIBRARY_PATH   # [내 PC] 이유는 4단계 참고

# [내 PC] 아래 두 줄이 없으면 unitree_rl_lab.sh -i 가 실패한다.
#   - 스크립트가 $ISAACLAB_PATH 값을 conda activate.d/setenv.sh 에 기록하는데,
#     2단계의 `isaaclab.sh --install` 은 이 디렉토리를 만들어 주지 않는다 (`--conda` 옵션만 만듦).
export ISAACLAB_PATH=~/rl_ws/src/IsaacLab
mkdir -p $CONDA_PREFIX/etc/conda/activate.d

./unitree_rl_lab.sh -i

# Shell을 재시작하여 설정을 완료

# 정상적으로 설치되었는지 확인
./unitree_rl_lab.sh -l
```
설정 후 Task 목록이 정상 출력됨을 확인한다.

### 4. RL 작업 셸 여는 법 `[내 PC]`

`.bashrc`가 매 터미널에서 ROS2 Humble을 source하기 때문에, conda 환경을 켜도 아래 두 변수가
ROS2 값으로 남아 Isaac Sim과 충돌한다. **학습·play를 실행하는 터미널에서는 매번 이 순서로 연다.**

| 변수 | ROS2가 넣는 값 | 문제 |
|------|----------------|------|
| `PYTHONPATH` | `/opt/ros/humble/.../python3.10/site-packages` 등 | Python 3.11 환경이 3.10용 패키지를 먼저 import함 |
| `LD_LIBRARY_PATH` | `/usr/local/cuda-13.0/lib64` (`.bashrc` CUDA 설정) | torch 2.7(cu128)이 CUDA 13 라이브러리를 잡아 버전 불일치 가능 |

```bash
# 새 터미널을 연 뒤
conda activate env_humanoid_rl
unset PYTHONPATH LD_LIBRARY_PATH

# Isaac Sim 내장 ROS2 Humble 라이브러리 사용 (ROS2 Bridge 확장 기동용)
export ROS_DISTRO=humble
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.11/site-packages/isaacsim/exts/isaacsim.ros2.bridge/humble/lib

# 이제 학습 / play 명령 실행
./unitree_rl_lab.sh -l
```

매번 치기 번거로우면 `~/.bashrc` 끝에 아래 함수를 추가하고 `env_humanoid_rl`만 치면 된다.
```bash
env_humanoid_rl() {
    conda activate env_humanoid_rl
    # ROS2(시스템 Python 3.10)와 CUDA13 경로를 걷어낸다
    unset PYTHONPATH LD_LIBRARY_PATH
    # Isaac Sim 내장 ROS2 Humble 라이브러리 사용 (시스템 ROS2 노드와는 DDS로 통신)
    export ROS_DISTRO=humble
    export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
    export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.11/site-packages/isaacsim/exts/isaacsim.ros2.bridge/humble/lib
    cd ~/rl_ws/src/humanoid-rl-course
}
```

**ROS2 Bridge를 시스템 ROS2가 아닌 내장 라이브러리로 켜는 이유**

시스템 ROS2 Humble은 Python 3.10에 묶여 있어 conda 환경(3.11) 안의 Isaac Sim에서 직접 쓰면 rclpy가 깨진다.
NVIDIA 권장 구성은 Isaac Sim 쪽은 확장에 내장된 Humble 라이브러리로 돌리고, 별도 터미널의 ROS2 노드는
시스템 Humble로 돌린 뒤 둘이 DDS로 통신하는 것이다. 양쪽 모두 `rmw_fastrtps_cpp`를 쓰고 `ROS_DOMAIN_ID`를
`.bashrc`에서 공유하므로 추가 설정 없이 토픽이 보인다.

| 위 export를 빼면 | 위 export를 넣으면 |
|------------------|--------------------|
| `RMW implementation not installed` 오류와 함께 ROS2 Bridge 확장만 꺼짐 (RL 실습에는 영향 없음) | Bridge 정상 기동, 다른 터미널의 `ros2 topic list`에 Isaac Sim 토픽 표시 |

> 반대로 ROS2 작업 터미널에서는 `conda activate`를 하지 않으면 된다. `(base)` 자동 활성화를 껐으므로
> 새 터미널은 기본적으로 ROS2용 시스템 Python 상태다.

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
| **4a. 실험3 경사** | 평지 정책의 지형 취약성 | `./unitree_rl_lab.sh -p --num_envs 10 --terrain slope` |
| **4b. 실험3 험지** | 굴곡/노이즈에 고꾸라짐 | `./unitree_rl_lab.sh -p --num_envs 10 --terrain rough` |

특정 ckpt를 지정할 때:

```bash
./unitree_rl_lab.sh -p --checkpoint /path/to/model_XXXX.pt --num_envs 100 --mask_upper_body
```

> `[내 PC]` VRAM이 8GB라 train 기본 환경 수(수천 개)로는 OOM이 날 수 있다.
> 처음에는 `--num_envs 1024` 정도로 낮춰 시작하고, 메모리에 여유가 있으면 올린다.
> ```bash
> ./unitree_rl_lab.sh -t --task Unitree-G1-29dof-Velocity --num_envs 1024
> ```

실습 시간 단축용 짧은 학습 예시:

```bash
./unitree_rl_lab.sh -t --task Unitree-G1-29dof-Velocity --max_iterations 2000
```

### play.py 실험 옵션

| 옵션 | 역할 |
|------|------|
| `--num_envs N` | 동시에 띄울 로봇(환경) 개수. play 기본값은 **10**. 학습 때는 보통 수천 개를 병렬로 돌리지만, play에서는 관찰용으로 작게 둔다. |
| `--mask_upper_body` | waist/arm/wrist action을 0으로 마스킹 (Leg-Only) |
| `--push_robots` | 3–5초 주기 torso push + **빨간 화살표**로 impulse 방향 시각화 (약 2초) |
| `--terrain` / `--terrain_type` | `flat` \| `slope` \| `rough` (slope/rough는 필드 전체 + 난이도 혼합 타일) |

