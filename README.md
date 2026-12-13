# 실사와 Synthbuster 구분

RAISE TIFF(실사)와 Synthbuster `fake` 폴더(AI)를 구분하는 작은 CNN입니다. `fake` 아래 dalle3, firefly, stable-diffusion-xl, midjourney-v5 같은 하위 폴더는 모두 같은 AI 클래스입니다. 스크립트는 데이터를 받지 않습니다. 실사 폴더와 AI 폴더 경로를 직접 넘깁니다.

높은 검증 정확도는 이 전처리(짧은 변 기준 중앙 정사각 자르기, 768 바이리니어 리사이즈, JPEG 품질 90, RGB와 고정 가우시안 고주파 잔차)를 거친 RAISE와 이 fake 폴더(하위 폴더 전체) 쌍에만 해당합니다.

## 설치

AMD GPU(RX 9070 XT 등)는 Python 3.12에서 DirectML을 씁니다. `torch_directml`이 설치되면 학습과 예측은 그 장치를 쓰고, 없으면 CUDA, 그것도 없으면 CPU를 씁니다. DirectML이면 노트북에 `privateuseone:0`이 출력됩니다.

```bat
py -3.12 -m pip install -r requirements.txt
py -3.12 -m pip install torch-directml
```

## 학습

`--real`은 RAISE TIFF를 받아 둔 폴더입니다. 그 경로는 사용하는 컴퓨터마다 다릅니다. `--ai` 예시는 Synthbuster fake 폴더입니다. 그 폴더는 하위 폴더까지 읽고, 그 안의 이미지는 모두 AI 하나입니다.

```bat
python train.py --real "RAISE TIFF를 받은 폴더" --ai "C:\Users\dongj\synthbuster\orig\fake"
```

읽을 수 없는 파일은 나누기 전에 빼고, 뺀 경로를 한 번씩 출력합니다. 그 파일 때문에 학습이 멈추지 않습니다. 시드 42로 읽힌 RAISE와 AI를 각각 80/10/10으로 나눕니다. Adam 학습률 0.0003, weight decay 0.0001, 배치 4, 최대 20에폭입니다. 처음 읽은 4채널 입력은 `cache/<이미지 크기>/`에 이미지마다 하나씩 저장하고, 이후 에폭은 그 파일을 읽어 TIFF를 다시 열지 않습니다. 이미지 크기가 바뀌면 다른 폴더를 씁니다. 각 분할에서 읽을 수 있는 RAISE의 4분의 1을 반올림해 혼합 재료로만 둡니다. 그 파일은 거짓 샘플이 되지 않습니다. 거짓(0)은 나머지 손대지 않은 실사이고, 참(1)은 거짓과 같은 장수입니다. 참의 절반은 재료 실사 둘을 가장자리 10~20픽셀만 페더링한 혼합이고, 나머지 절반은 재료 실사 하나에 Synthbuster 조각을 같은 페더로 덮습니다. 거짓으로 쓴 사진은 참 혼합에 넣지 않습니다. 섞인 이미지는 폴더에 쓰지 않고 샘플을 불러올 때 만듭니다. 학습 에폭마다 패치 위치와 크기를 다시 뽑고, 검증과 테스트는 시드 42로 고정합니다. 768 입력은 64픽셀 영역으로 64픽셀씩 나눕니다. 각 창은 64×64 로짓 맵을 반환합니다. 맵의 (i, j)는 그 창 픽셀 (i, j)이고, 창이 이미지 (y, x)에서 시작하면 마스크 (y+i, x+j)와 짝입니다. 라벨은 픽셀입니다. 합성에 쓴 알파에서 두 사진이 함께 섞인 곳만 1이고, 알파가 0이거나 1인 곳(페더 밖, 조각의 순수한 안쪽, 손대지 않은 실사)은 0입니다. 학습 손실은 그 에폭에 뽑힌 창 안 픽셀의 BCE 평균입니다. 뽑기는 에폭 전체에서 섞인 픽셀이 들어 있는 창과 없는 창의 수를 같게 맞춥니다. 두 종류가 다 있는 이미지는 그 안에서 더 적은 쪽 개수만큼 각 종류를 냅니다. 손대지 않은 실사도 섞인 픽셀이 없는 창을 내고, 많은 쪽은 그 개수만큼 무작위로 뽑습니다. 뽑기는 학습 에폭마다 다시 합니다. 검증과 테스트는 그 창들의 픽셀을 모두 셉니다. accuracy, false_real_rate, false_ai_rate, val_loss는 픽셀 분류에 대한 값입니다. 얼리 스탑도 그 픽셀 val_loss를 따릅니다. 검증 손실이 3에폭 연속으로 줄지 않으면 멈추고, 검증 손실이 가장 낮은 가중치를 `checkpoints/best.pt`에 저장합니다. 나중에 본 적 없는 사진 하나의 예측은 모든 픽셀 로짓의 최댓값입니다. 각 학습은 같은 가중치를 `checkpoints/run-날짜시간.pt`에도 남기며, 이전 run 파일은 덮어쓰지 않습니다. 미리 학습된 가중치는 없습니다.

## Jupyter

같은 학습을 노트북에서 하려면 이 폴더에서 `train.ipynb`를 엽니다.

```bat
py -3.12 -m pip install -r requirements.txt
py -3.12 -m pip install torch-directml
py -3.12 -m pip install jupyter
jupyter notebook train.ipynb
```

노트북은 위에서부터 실행합니다. 경로 칸의 실사 폴더는 RAISE TIFF를 받아 둔 폴더로 바꿉니다. AI 폴더 예시는 `C:\Users\dongj\synthbuster\orig\fake`입니다. 마지막 칸에 이미지 한 장의 경로를 넣으면 `실사` 또는 `AI 생성`만 출력합니다. 전처리, 모델, 학습 규칙은 `train.py`와 같습니다.

## 예측

학습과 같은 전처리와 같은 고정 잔차를 씁니다. 본 적 없는 사진 하나는 모든 픽셀 로짓의 최댓값으로 판정합니다.

```bat
python predict.py image.jpg
```

출력은 `실사` 또는 `AI 생성`입니다.
