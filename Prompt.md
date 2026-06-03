# Prompt.md

이 문서는 본 프로젝트(논문 *Deep Reinforcement Learning for Selection of Dispatch
Rules for Scheduling of Production Systems*, Alexopoulos et al., *Applied Sciences*
2025, 15(1), 232의 재현 구현)를 진행하는 동안 사용자가 Claude에게 준 프롬프트와,
현재까지 완료된 작업 내용을 기록한 파일입니다.

---

## 1. 사용자 프롬프트 (원문)

### 프롬프트 1

> https://www.mdpi.com/2076-3417/15/1/232 다음 논문의 소스 코드를 사용해서 구현하는 코드를
> 작성해봐.
> 1. 코드를 작성하고 github에 올리고
> 2. 이 코드를 사용하는 방법을 step-by-step으로 안내하는 보고서를 작성해
> 3. github에 현재 프롬프트 PROMPTS.md 에 올려놓도록 해.

### 프롬프트 2

> 현재까지 진행한 내용을 Prompt.md파일로 작성해서 다운로드 받을 수 있게해줘.

---

## 2. 작업 전제 / 중요한 사항

- 해당 논문에는 **공개된 소스 코드 저장소(GitHub 링크 등)가 명시되어 있지 않습니다.**
  따라서 원저자 코드를 그대로 가져온 것이 아니라, 논문에 기술된 방법
  (MDP 정식화, DQN, dispatch rule, 이산사건시뮬레이션(DES), makespan 기반 보상)을
  **충실히 재현(faithful reproduction)** 하는 코드를 작성했습니다.
- 자전거 휠 조립 부서의 정확한 설비/가공시간 표는 논문 본문에서 확보되지 않아,
  공정 구조를 대표하는 **합리적 파라미터(representative values)** 로 모델링했습니다.
  실제 수치가 있으면 `data/bicycle_case.py` 의 상수만 교체하면 됩니다.
- GitHub 업로드는 Claude가 직접 push할 인증 권한이 없어, 완성된 git 저장소를 만들고
  push 명령을 안내하는 방식으로 진행할 예정입니다(아직 git 초기화 전 단계).

---

## 3. 논문 핵심 요약 (구현 기준)

- **문제**: job shop 스케줄링, 목표는 production makespan 최소화.
- **방법**: DQN(Deep Q-Network) 에이전트가 각 결정 시점에서 자원(machine)에 적용할
  dispatch rule을 선택.
- **MDP**: state = 공장 현황 피처, action = dispatch rule 선택, reward = makespan 기반.
- **비교 baseline**: SPT, LPT, MTRJ, RANDOM (+ 본 구현에서는 FIFO 추가).
- **사례**: 자전거 생산(휠 조립 부서)의 DES 모델, 100개 테스트 시나리오로 평가.

---

## 4. 현재까지 완료한 작업 (진행 상황)

### 완료됨

1. **프로젝트 구조 생성** — `drl-dispatch-scheduling/`
   ```
   config.py                기본 하이퍼파라미터 / dispatch rule 목록
   src/
     domain.py              제품유형·자원·작업(operation)·태스크·문제 인스턴스 모델
     dispatch_rules.py      SPT / LPT / MTRJ / FIFO / RANDOM 규칙
     environment.py         이산사건시뮬레이션 + Gym 형식 step/reset 환경
     dqn_agent.py           Q-network, 리플레이 버퍼, 타깃 네트워크, ε-greedy
     baselines.py           고정 규칙 / 학습 에이전트 실행기
     utils.py               시드 고정, 이동평균
   data/
     bicycle_case.py        자전거 휠 조립(유연 job shop) 인스턴스 생성기
   scripts/
     train.py               DQN 학습 (체크포인트 resume 지원)
     evaluate.py            DRL vs 고정 규칙 비교(100 시나리오)
   tests/
     test_smoke.py          엔드투엔드 스모크 테스트
   requirements.txt / .gitignore
   ```

2. **동작 검증**
   - 스모크 테스트 전부 통과(환경이 끝까지 실행, baseline이 모든 작업 스케줄, 소형 학습 루프 OK).
   - 학습 → 평가 파이프라인 정상 작동 확인.
   - 초기 사례가 병목 지배적이어서 dispatch 선택 효과가 작던 문제를 발견 →
     **병렬·유연 설비 + 제품별 가공시간 차이**를 가진 사례로 재설계하여
     dispatch 선택이 makespan을 10% 이상 좌우하도록 개선.
   - 희소 보상 문제를 **잠재 기반 보상 성형(potential-based reward shaping, Ng et al. 1999)**
     으로 완화(최적 정책은 불변, 신용 할당 개선).
   - 학습 속도 개선을 위해 `learn_every`(N스텝마다 1회 학습)와 체크포인트 `--resume` 추가.

3. **부분 학습 수행**
   - 4,500 에피소드 확장 스케줄 중 1차 청크(0~1,500 에피소드) 학습 완료 및 체크포인트 저장.

### 아직 남은 작업 (To-Do)

- [ ] 남은 학습 청크(1,500~4,500 에피소드) 이어서 수행 후 최종 수렴.
- [ ] 100개 미학습 시나리오로 최종 평가(DRL vs SPT/LPT/MTRJ/FIFO/RANDOM) 및 결과 표 확정.
- [ ] `README.md` 작성(영문 개요 + 사용법).
- [ ] `REPORT.md` 작성(한국어, 줄글 위주, step-by-step 사용 안내 보고서).
- [ ] `PROMPTS.md` 작성(사용자 프롬프트 원문 보관 — 본 파일과 동일/연계).
- [ ] `LICENSE`(MIT) 추가.
- [ ] `git init` → 커밋 → 패키징(zip) 및 GitHub push 명령 안내(또는 커넥터 사용).

### 현재 정량 결과 (잠정, 1,500 에피소드 시점 — 미수렴)

| 방법    | 평균 makespan |
|---------|--------------:|
| LPT     | ~120.8 |
| MTRJ    | ~120.8 |
| RANDOM  | ~124.0 |
| **DRL** | ~124.3 (미수렴, 추가 학습 필요) |
| FIFO    | ~125.9 |
| SPT     | ~133.3 |

> 주의: DRL 수치는 학습 미완료 상태의 잠정값입니다. 확장 학습을 마치면 LPT/MTRJ 수준으로
> 수렴하는 것을 목표로 합니다. 위 표는 정직한 중간 결과이며 최종값이 아닙니다.

---

## 5. 빠른 실행 방법(참고)

```bash
cd drl-dispatch-scheduling
pip install -r requirements.txt

# 학습 (처음부터)
python scripts/train.py --episodes 1500 --eps-decay-episodes 4000 --seed 42

# 이어서 학습 (체크포인트 resume)
python scripts/train.py --resume --start-ep 1500 --episodes 1500 --eps-decay-episodes 4000

# 평가 (DRL vs 고정 규칙, 100 시나리오)
python scripts/evaluate.py --scenarios 100 --seed 12345

# 테스트
python tests/test_smoke.py
```

---

*작성 시점 기준의 진행 상황 요약 파일입니다. 이후 단계(최종 학습·평가·문서화·GitHub 업로드)는
다음 작업에서 이어집니다.*
