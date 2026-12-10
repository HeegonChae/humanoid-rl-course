# Humanoid RL Course: 집 데스크톱(RTX 5070 Ti) 설치·학습 가이드

> `README.md`는 **노트북(RTX 5070 Laptop 8GB)** 기준으로 고쳐 쓴 문서다.
> 이 문서는 **집 데스크톱**에 설치하고, 다른 PC에서 **SSH로 접속해 학습**하는 경우만 다룬다.
> Course Labs(실습 명령, play 옵션)는 `README.md`의 "Course Labs" 절과 같으니 그쪽을 본다.

작성일 2026-12-08. 집 PC 상태는 SSH로 직접 조회한 값이다.

## 환경 비교

| 항목 | 노트북 (`README.md` 기준) | 집 데스크톱 (이 문서) |
|------|---------------------------|-----------------------|
| OS | Ubuntu 22.04.5 | Ubuntu 24.04.5 |
| GPU | RTX 5070 Laptop, VRAM 8GB, driver 580 | RTX 5070 Ti, VRAM 16GB, driver 595.112.07 |
| RAM / 디스크 | 30GB / 여유 78GB | 31GB / 여유 584GB |
| ROS2 | Humble 설치됨 (시스템 Python 3.10) | **없음** |
| conda, git-lfs, cmake, gcc | 처음엔 conda, git-lfs 없음 | **모두 없음** (git, tmux는 있음) |
| 접속 | 직접 사용 | Tailscale + SSH (`ssh higony_home`) |
| 화면 | 모니터 있음 | 원격이라 `--headless` 학습 위주 |
| 레포 위치 | `~/rl_ws/src/humanoid-rl-course` | 같음 (https로 clone됨, `init/setup_isaac_sim` 브랜치로 전환) |

> ROS2가 없으므로 `README.md`의 **4단계(RL 작업 셸)와 `conda config --set auto_activate false`는 필요 없다.**
> 그 두 가지는 ROS2(Python 3.10)와 conda(Python 3.11)가 충돌하는 문제를 막으려는 장치였다.
> 나중에 집 PC에 ROS2를 설치하면 그때 `README.md` 4단계를 적용한다.

## 현재 진행 상태 (2026-12-08 조회)

| 단계 | 상태 |
|------|------|
| Tailscale, SSH 서버, tmux | 완료 |
| 레포 clone (`~/rl_ws/src/humanoid-rl-course`) | 완료 (`init/setup_isaac_sim` 브랜치, commit `c4544c6`로 전환함) |
| git-lfs, cmake, gcc 설치 | **할 일** |
| Miniconda 설치 | **할 일** |
| conda 환경 `env_humanoid_rl`, Isaac Sim 5.1.0, PyTorch | **할 일** |
| Isaac Lab (`~/rl_ws/src/IsaacLab`, v2.3.1) | **할 일** |
| LFS 파일 받기 (`git lfs pull`) | **할 일** (USD 모델과 `model_*.pt`가 아직 포인터 파일) |
| `./unitree_rl_lab.sh -i` | **할 일** |

설치 전에 이 표를 다시 조회하고 싶으면 노트북에서 `ssh higony_home`으로 접속해 각 폴더와 `conda env list`를 본다.

## 접속과 작업 방식

```bash
# 노트북에서 집 PC로 접속 (~/.ssh/config에 higony_home 별명이 등록되어 있다)
ssh higony_home

# 오래 걸리는 작업은 tmux 안에서 한다. 접속이 끊겨도 작업이 계속된다.
tmux new -s rl           # 새 세션 시작
# 끊긴 뒤 다시 들어올 때: tmux attach -t rl
# 세션에서 잠깐 빠져나올 때: Ctrl+B 누른 뒤 D
```

VS Code에서는 `F1` → `Remote-SSH: Connect to Host` → `higony_home`을 고른다.

## 0. 사전 준비

```bash
# 빌드 도구와 git-lfs (USD 모델·체크포인트가 LFS로 관리됨)
sudo apt update && sudo apt install -y git-lfs cmake build-essential

# Miniconda 설치
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda.sh
bash ~/miniconda.sh -b -p ~/miniconda3
~/miniconda3/bin/conda init bash
# SSH를 끊고 다시 접속하거나 tmux 새 창을 연 뒤 `conda --version`으로 확인
```

> 새 conda에서 `conda create` 때 이용약관(ToS) 동의 오류가 나면, 오류 메시지가 안내하는 `conda tos accept` 명령을 따른다.

## 1. Isaac Sim 설치

`README.md` 1단계와 같다. 명령은 그대로 쓰되 **마지막 확인만 다르다.**

```bash
conda create -n env_humanoid_rl python=3.11
conda activate env_humanoid_rl
pip install --upgrade pip

pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com

# RTX 5070 Ti도 Blackwell 세대라 cu128이 필수다. 바꾸지 말 것.
# 집 PC에는 CUDA 툴킷이 없어도 된다. 이 PyTorch 패키지가 필요한 CUDA 라이브러리를 포함한다.
pip install -U torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
```

- `README.md`의 확인용 `isaacsim` 명령은 시뮬레이터 **창**을 띄운다. SSH에는 화면이 없어 실패하므로 여기서는 쓰지 않는다. 2단계 끝에서 `--headless`로 확인한다.
- 첫 실행 때 라이선스(EULA) 동의 질문이 나오면 `Yes`를 입력한다.
- 첫 구동은 확장 기능을 내려받느라 10분 정도 걸린다.

## 2. Isaac Lab 설치

```bash
cd ~/rl_ws/src
git clone https://github.com/isaac-sim/IsaacLab.git --branch v2.3.1
cd IsaacLab

# 0단계에서 cmake, build-essential을 이미 설치했다. 따로 할 일 없음.
./isaaclab.sh --install

# 정상 설치 확인 (창 없이 실행)
./isaaclab.sh -p scripts/tutorials/00_sim/create_empty.py --headless
```

> `README.md` 맨 위 배지는 Isaac Lab `2.3.2`로 적혀 있지만 설치 명령은 `v2.3.1`이고, 노트북에도 `v2.3.1`이 설치되어 있다.
> 같은 환경을 맞추려고 **`v2.3.1`을 쓴다.** 배지가 오래된 것으로 보인다.

## 3. Humanoid RL Course 설치

레포는 이미 clone되어 있다. LFS 자산만 받고 설치한다.

```bash
cd ~/rl_ws/src/humanoid-rl-course
git lfs install
git lfs pull     # 129바이트 포인터 파일이던 USD 모델과 model_*.pt가 실제 파일로 바뀐다

conda activate env_humanoid_rl

# 이 두 줄이 없으면 unitree_rl_lab.sh -i 가 실패한다 (README.md 3단계 설명과 같은 이유)
export ISAACLAB_PATH=~/rl_ws/src/IsaacLab
mkdir -p $CONDA_PREFIX/etc/conda/activate.d

./unitree_rl_lab.sh -i
# 셸을 다시 열고(SSH 재접속) conda activate env_humanoid_rl 한 뒤 확인
./unitree_rl_lab.sh -l     # Task 목록이 출력되면 성공
```

- 집 PC의 레포는 **GitHub https 주소**로 받았다. 읽기는 되지만 집 PC에서 `git push`하려면 로그인 설정이 필요하다. 코드는 노트북에서 push하고 집 PC에서 `git pull`하는 방식이 간단하다.
- 집 PC의 레포는 노트북과 같은 `init/setup_isaac_sim` 브랜치(commit `c4544c6`)로 전환했다. 이 브랜치의 `README.md`는 노트북 기준(`[내 PC]` 표시)이므로, 집 PC에서는 `README.md` 대신 이 문서를 따른다.

## 4. 학습 돌리기 (SSH, 화면 없이)

먼저 **20번만 돌리는 시험**으로 학습이 시작되는지, 메모리가 얼마나 드는지 본다.
**`--max_iterations`를 빼면 기본값인 50000번을 돌려서 몇 시간에서 하루가 걸린다.** 시험할 때는 아래 명령을 그대로 쓴다.

```bash
ssh higony_home
tmux new -s rl
conda activate env_humanoid_rl
cd ~/rl_ws/src/humanoid-rl-course

# 학습 전 점검: 아래 두 명령에 아무것도 나오지 않아야 한다.
# (끝나지 않는 시험 스크립트 create_empty.py가 남아 있으면 GPU와 CPU를 나눠 써서 학습이 느려진다)
pgrep -af "create_empty|isaaclab.sh"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader

# 시험 학습 (20번)
./unitree_rl_lab.sh -t --task Unitree-G1-29dof-Velocity --num_envs 1024 --max_iterations 20 2>&1 | tee ~/train_test.log
```

끝나면 오류와 마지막 반복 번호를 확인한다.

```bash
grep -n -E "Learning iteration|Traceback|Error" ~/train_test.log | tail -8
```

`Learning iteration 19/20`까지 올라가고 `Traceback`이 없으면 정상이다.
이 PC에서 확인한 값(2026-12-09, `--num_envs 1024`, 다른 프로세스 없음)은 반복 1회 약 0.95초, 20번 전체 약 20초, 초당 약 25,900 스텝이다.

시험이 통과하면 `--max_iterations`를 정해서 본 학습을 돌린다.

```bash
# 실습용으로 줄인 학습 (2000번)
./unitree_rl_lab.sh -t --task Unitree-G1-29dof-Velocity --num_envs 1024 --max_iterations 2000
```

- `-t`(학습)는 스크립트 안에서 `--headless`를 자동으로 붙인다. 따로 쓰지 않아도 된다.
- **`--max_iterations`**: 시험은 20, 실습용은 2000(`README.md` 권장값), 생략하면 50000이다. 50000번은 반복 1회 약 0.95초로 계산하면 약 13시간이다. 다른 프로세스가 CPU를 쓰면 더 걸린다(그런 상태에서 ETA 20시간 57분이 표시된 적이 있다).
- **`--num_envs`**: 노트북 8GB에서는 1024로 시작하라고 되어 있다. 이 PC에서 1024개일 때 학습 중 GPU 메모리는 약 9.7GB / 16GB였다. 2048개는 넘칠 가능성이 있다(추정). 다른 창에서 `nvidia-smi`로 메모리 사용량을 보면서 올린다.
- 학습 기록은 `logs/rsl_rl/unitree_g1_29dof_velocity/<날짜_시간>/` 아래에 실행할 때마다 새 폴더로 저장된다. 이 폴더들은 git이 추적하지 않는다(`git status`에 `??`로 표시).
- play에서 `--checkpoint`를 생략하면 **가장 최근 폴더**의 모델을 고른다. 시험용 폴더가 쌓여 있으면 시험 모델이 선택되므로, `--checkpoint`로 기준 모델(`logs/rsl_rl/unitree_g1_29dof_velocity/2026-07-19_02-27-42/model_47500.pt`)을 지정하거나 시험용 폴더를 지운다.

학습 그래프 보기(TensorBoard):

여기서 **“다른 tmux 창”은 새 터미널이 아니라, tmux 안에서 만든 별도의 작업 창(window)**을 뜻한다.
터미널을 하나 더 열어도 `tmux attach -t rl`로 **같은 세션(작업 공간 묶음)**에 접속하면 화면과 입력을 공유한다.
한쪽의 입력이나 창 전환이 다른 쪽에도 보이는 것은 정상이다.

**방법 A — tmux 안에 새 창 만들기 (SSH가 끊겨도 TensorBoard 유지):**

1. 학습이 실행 중인 tmux에서 **`Ctrl+B`를 누른 뒤 손을 떼고 `C` 키**를 누른다(Shift 없이 소문자 `c`). 새 창이 열려도 기존 창의 학습은 계속된다.
2. 새 창에서 아래 명령으로 학습 때와 같은 conda 환경과 프로젝트 폴더를 선택한 뒤 TensorBoard를 실행한다.

```bash
conda activate env_humanoid_rl
cd ~/rl_ws/src/humanoid-rl-course
tensorboard --logdir logs/rsl_rl --port 6006
```

창 전환은 **`Ctrl+B` → `0`**, **`Ctrl+B` → `1`**로 한다(기본 설정 기준).
같은 세션에 붙은 터미널은 창 전환도 함께 보일 수 있지만, 학습과 TensorBoard는 각 창에서 독립적으로 실행된다.
학습 창에서 TensorBoard를 실행하려고 **`Ctrl+C`로 학습을 중단하지 않는다.**

**방법 B — 두 터미널에서 서로 다른 화면 유지하기:**

집 PC에 연결된 새 일반 터미널을 열고, **`tmux attach -t rl`을 하지 않은 상태에서** 위의 세 명령을 실행해도 된다.
노트북의 일반 터미널이라면 먼저 `ssh higony_home`으로 접속한다.
TensorBoard에는 tmux가 꼭 필요하지 않지만, 일반 SSH 터미널에서 실행하면 접속이 끊길 때 종료될 수 있다.

> `logs/rsl_rl`은 **현재 폴더를 기준으로 찾는 경로(상대 경로)**이므로, 위의 `cd` 명령을 빠뜨리지 않는다.

그다음 VS Code Remote-SSH의 **포트(Ports) 탭**에서 6006번을 전달하면 노트북 브라우저에서 `http://localhost:6006`으로 열린다.
`tensorboard`가 없다는 오류가 나면 `pip install tensorboard`를 먼저 한다.

## 5. 학습된 로봇 보기 (play)

`./unitree_rl_lab.sh -p`(play)는 시뮬레이터 창이 필요하다. SSH만으로는 화면이 나오지 않으므로 아래 둘 중 하나를 쓴다.

| 방법 | 설명 |
|------|------|
| **영상으로 저장** | `play.py`에 `--video` 옵션이 있고 Isaac Lab의 `--headless` 옵션도 받는다. `--video`를 쓰면 카메라가 자동으로 켜진다. 예: `./unitree_rl_lab.sh -p --headless --video --video_length 400 --num_envs 10` |
| **데스크톱 화면으로 보기** | 집 PC 데스크톱 세션에서 실행하고 RustDesk, Sunshine + Moonlight, Isaac 스트리밍 중 하나로 화면을 본다. |

- 영상 저장 위치와 `--headless`와 `--video`를 함께 쓴 동작은 코드에서 옵션 처리만 확인했고 **직접 실행해 보지는 않았다.**
- 화면 공유는 집 PC가 **Xorg 세션**(`echo $XDG_SESSION_TYPE`가 `x11`)이어야 한다. 현재 확인된 값은 `x11`이다.
- 집 PC에 모니터가 없으면 NVIDIA 그래픽이 화면을 만들지 않아 검은 화면이 나올 수 있다. HDMI 더미 플러그를 꽂으면 해결된다.

## 막혔을 때

| 증상 | 확인할 것 |
|------|-----------|
| Isaac Sim 첫 실행이 실패하거나 화면 관련 오류 | Ubuntu 24.04와 드라이버 595 조합은 이 문서로 검증되지 않았다. 드라이버와 OS를 먼저 의심하고 Isaac Sim 5.1 공식 요구사항을 확인한다. |
| 학습 중 `out of memory` | `--num_envs`를 절반으로 낮춘다. |
| `unitree_rl_lab.sh -i` 실패 | 3단계의 `ISAACLAB_PATH` 지정과 `mkdir -p $CONDA_PREFIX/etc/conda/activate.d`를 했는지 확인한다. |
| `model_*.pt`나 USD가 129바이트 | `git lfs pull`을 하지 않은 것이다. |
| 접속이 끊김 | `tmux attach -t rl`로 다시 들어간다. 학습은 계속 돌고 있다. |

## 이 문서에서 검증하지 못한 것

- Ubuntu 24.04 + 드라이버 595 + Isaac Sim 5.1.0 조합의 동작
- `--num_envs`의 16GB 적정값
- `--headless --video` play의 영상 저장 위치와 동작
- 집 PC에서 아직 설치하지 않은 단계의 실제 소요 시간과 오류 여부
