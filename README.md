# 時系列Keypoint検出モデル (Temporal Keypoint Detection Model)

トマトの葉の萎れを定量化するために開発された、時系列情報を統合した追跡型Keypoint検出モデルです。過去のフレーム情報（画像および追跡位置）を利用することで、オクルージョン（隠れ）に頑健な検出と追跡を実現します。

## 1. モデル概要図 (Model Architecture)
**モデルアーキテクチャ**:
![Model Diagram](/home/ohnuma/20251228_WiltTracker/model_diagram.png)

## 2. 実装詳細

### パッケージ構成 (`wilt_tracker/`)
本プロジェクトは `wilt_tracker` パッケージとして構成されています。

```bash
wilt_tracker/
├── metrics/       # データセット定義
│   └── dataset.py # LeafTrackingDataset
├── models/        # モデル定義・Loss
│   ├── temporal_net.py # TemporalKeypointModel
│   └── loss.py         # MaskedKeypointLoss
└── utils/         
```

### モデルの技術的特徴
*   **Temporal Gating Mechanism**: 現在と過去の特徴を動的に統合するゲート機構。
*   **Input Streams**: 現在画像(RGB) + 過去画像(RGB+Heatmap)。

## 3. 実行方法

### 環境設定
```bash
# WiltAnnotation環境を使用
export PYTHONPATH=$PYTHONPATH:.
```

### 学習 (Training)
設定ファイル (`config/default_config.yaml`) を編集してパラメータを調整可能です。

```bash
/home/ohnuma/anaconda3/envs/WiltAnnotation/bin/python scripts/train.py --config config/default_config.yaml
```

**主な設定項目 (config.yaml)**:
```yaml
data:
  past_frames: 5
  scale_factor: 3.0
training:
  epochs: 50
  batch_size: 32
experiment:
  save_dir: "checkpoints"
```

### 検証 (Evaluation)
```bash
/home/ohnuma/anaconda3/envs/WiltAnnotation/bin/python scripts/evaluate.py --model_path checkpoints/best_model.pth
```

## 4. 依存ライブラリ
*   `torch`, `torchvision`
*   `numpy`, `Pillow`, `tqdm`, `pyyaml`
*   `cv2` (Visualization)

## 5. コード解説 (Code Explanations)

各スクリプトおよびモジュールの役割は以下の通りです。

### パッケージ (`wilt_tracker/`)
*   **`wilt_tracker/data/dataset.py`**
    *   **クラス**: `LeafTrackingDataset`
    *   **機能**: CSVフォーマットのアノテーションを読み込み、時系列順に並べ替えて学習用サンプルを作成します。
    *   **詳細**: コンテキストクロップ（葉の周辺領域の切り出し）や、過去フレームのヒートマップ生成もここで行われます。データリーケージを防ぐための日付単位のデータ分割も実装されています。

*   **`wilt_tracker/models/temporal_net.py`**
    *   **クラス**: `TemporalKeypointModel`
    *   **機能**: ネットワーク本体の定義。
    *   **詳細**: `resnet18` をバックボーンとし、過去の時系列情報を現在の推論に反映させる「Temporal Gating Mechanism」を含みます。現在フレームと過去フレームの特徴をSigmoidゲートを通して統合します。

*   **`wilt_tracker/models/loss.py`**
    *   **クラス**: `MaskedKeypointLoss`
    *   **機能**: 損失関数（MSE Loss + BCE Loss）。
    *   **詳細**: 部分的なアノテーションに対応するため、学習対象の葉のみにLossを適用するマスキング処理が含まれています。

### スクリプト (`scripts/`)
*   **`scripts/train.py`**
    *   **機能**: 学習実行スクリプト。
    *   **詳細**: `config.yaml` を読み込み、データローダーとモデルを初期化し、学習ループ（Epochs処理、バリデーション、モデル保存）を実行します。

*   **`scripts/evaluate.py`**
    *   **機能**: 推論・検証スクリプト。
    *   **詳細**: 学習済みモデルを読み込み、テストデータに対して推論を行います。「Oracle Mode」（過去の正解を使用）や「None Mode」（過去情報なし）など複数の条件下での評価が可能であり、画像への可視化出力も行います。

### 設定 (`config/`)
*   **`config/default_config.yaml`**
    *   **機能**: 学習用設定ファイル。
    *   **詳細**: エポック数、バッチサイズ、学習率、データパスなど、実験パラメータを一元管理します。
