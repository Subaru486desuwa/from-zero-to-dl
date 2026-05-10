# 05 · Kaggle 实战

经典入门题 + 一个 Playground 比赛。

## 子项目

| 目录 | 题目 | 主要技术 |
|---|---|---|
| `cv_digit_recognizer/` | Digit Recognizer (MNIST 变体) | CNN |
| `tabular_titanic/` | Titanic | 随机森林 + XGBoost |
| `tabular_house_prices/` | House Prices: Advanced Regression | sklearn baseline |
| `irrigation_s6e4/` | Playground Series S6E4 灌溉预测 | LightGBM + XGBoost + CatBoost ensemble |
| `data_practice_csv/` | 数据练习用 csv（boston/dogs/imdb/starbucks） | pandas/numpy 练习 |

## 数据集说明

`tabular_titanic` 和 `tabular_house_prices` 数据集体积小，已包含。

`cv_digit_recognizer`、`irrigation_s6e4` 数据集较大（>30M），**未上传**：
- Digit Recognizer: <https://www.kaggle.com/competitions/digit-recognizer/data>
- S6E4 Irrigation: <https://www.kaggle.com/competitions/playground-series-s6e4/data>
  - 下载后放在 `irrigation_s6e4/` 顶层（train.csv / test.csv / sample_submission.csv）
