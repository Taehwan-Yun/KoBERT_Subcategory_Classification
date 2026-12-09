# KoBERT Subcategory Classification

크몽(Kmong) IT·프로그래밍 서비스 제목을 KoBERT(`skt/kobert-base-v1`)로 미세조정해 하위 카테고리 50개 중 하나로 분류합니다 (DigitalHana 프로젝트).

## 구조

```
crawl.py     크몽 서비스 제목·카테고리 크롤링 (Selenium + Chrome)
train.py     KoBERT 학습 (층화 80/20 학습/시험 분할)
predict.py   학습한 모델로 서비스 하위 카테고리 예측
src/         data.py(데이터·토크나이저), model.py(분류 모델), utils.py(공통 함수)
data/        kmong_subcategory_it.csv(학습 데이터), Service_Data.csv(예측 대상)
```

## 실행

```bash
pip install -r requirements.txt

python train.py                              # outputs/model.pt, history.csv, metrics.json
python predict.py                            # outputs/Service_Data_subcat.csv (세부분류 열 추가)
python predict.py --text "쇼핑몰 홈페이지 제작"
python crawl.py --category_id 6 --max_page 327
```

- 기본 설정은 원래 노트북과 같습니다: max_len 64, batch 64, lr 5e-5(cosine, warmup 10%), epoch 15, dropout 0.5. 인자는 `--help`로 확인합니다.
- 원래 노트북(Colab GPU)의 시험 정확도는 epoch 15에서 약 0.76이었습니다.
