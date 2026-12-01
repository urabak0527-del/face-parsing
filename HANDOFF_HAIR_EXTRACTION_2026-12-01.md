# Hair Extraction Verification Handoff

更新日：2026年12月1日

## 1. プロジェクト目的

Frontier Chronicles向けの髪型素材制作。
FLUX.2 Klein 4Bで生成した髪型画像からBiSeNet face parsingを利用して髪領域を抽出し、最終的に透明背景の独立した髪型PNG素材を作成する。

現在は抽出マスクの品質改善を検証している。

## 2. 環境

- WSL2 Ubuntu 24.04
- GPU: NVIDIA GeForce RTX 5070 12GB
- Python: ~/ComfyUI/.venv/bin/python
- Repository: ~/hair-extraction/face-parsing
- Branch: main
- Fork: https://github.com/urabak0527-del/face-parsing
- Upstream: https://github.com/yakhyo/face-parsing

最終確認済みHEAD：
722d2d61bb7fcb8eea52f6d80159473810bcda89

## 3. モデルと入力画像

- BiSeNet ResNet34
- Classes: 19
- Hair class ID: 17
- Checkpoint: weights/resnet34.pt
- Input:
  ~/frontier-chronicles-comfyui/assets/hairstyles/candidates/FC_Hair_Klein_Reference_001.png
- Input size: 784x1040 RGB

## 4. 完了した検証

### 前処理比較

Direct Resize / Black Letterbox / Mean Letterboxを比較済み。

3方式とも主要な髪領域を認識。
前処理方式の優劣は未確定。

### Probability Threshold

0.3 / 0.5 / 0.8を比較済み。

0.5は探索的な候補であり、最終仕様ではない。

### Probability → Alpha

スクリプト：
tools/create_probability_alpha.py

出力：
~/hair-extraction/outputs/alpha_conversion_001/

比較方式：
- Direct Resize
- Mean Letterbox

変換カーブ：
- Linear
- Smoothstep (0.15 - 0.85)
- Threshold + Feather (0.25 - 0.55)

生成物：
- RGBA PNG 6枚
- Alpha map 6枚
- 黒・グレー・白背景プレビュー18枚
- conversion_metadata.json

### 評価結果

Linear：
顔領域が残りすぎる。

Smoothstep：
髪内部と輪郭のバランスが現時点で最も良好。
暫定第一候補。

Threshold + Feather：
顔領域の抑制は良好だが、細い毛が失われる可能性がある。

いずれも最終採用は未決定。

## 5. RGB色汚染分析

Smoothstepのアルファ値別に元画像のRGBを集計済み。

Direct ResizeのRGB中央値：

| Alpha | RGB |
|---|---|
| 1-63 | 181,177,156 |
| 64-127 | 169,119,97 |
| 128-191 | 130,90,70 |
| 192-254 | 29,28,26 |
| 255 | 25,24,23 |

Mean Letterboxも類似した傾向。

低アルファ領域には明るい暖色系、中間領域には赤茶色系が多い。
高アルファ領域は暗色中心。

ただし、全画像の集計値であり、背景色と肌色を完全には区別できていない。

## 6. 空間的なマスク診断

出力：
~/hair-extraction/outputs/contamination_diagnostics_001/

各方式について以下を生成済み。

- alpha_band_map.png
- alpha_band_overlay.png

色の定義：
- Blue: alpha 1-63
- Yellow: alpha 64-127
- Orange: alpha 128-191
- Green: alpha 192-254
- Red: alpha 255

視覚評価：

- 髪内部の高確率領域は比較的良好。
- 額、頬、首などに低確率の誤検出が存在。
- 髪の外周には複数の確率帯が存在。
- 外周の低確率領域には浮き毛が含まれる可能性がある。

単純な色補正だけでは解決できない。
Spatial Mask Cleanupが先に必要。

## 7. 次の作業：Spatial Mask Cleanup

次回の最優先工程。

目的：
髪のコア領域を利用して、顔などの誤検出を除去しながら外周の髪を維持する。

推奨する検証：

1. Smoothstepを暫定基準にする。
2. alpha >= 192を髪のコア領域候補として調査。
3. コア領域からの距離と周辺確率を分析。
4. 頬・額・首の孤立した誤検出を調査。
5. 本体から離れた浮き毛を消さない方法を検討。
6. Direct ResizeとMean Letterboxで比較。
7. 黒・白・グレー背景で再評価。

注意：
最大連結成分だけで処理しない。
細い浮き毛が分離している場合に消失する危険がある。

アルファ192は暫定的な分析基準であり、最終閾値ではない。

## 8. その後の工程

Spatial Mask Cleanupの評価後にColor Decontaminationを検討する。

髪の黒色・銀色のハイライトを損なわず、外周の背景色や肌色の混入を抑える。

## 9. 保護事項

- 既存出力を上書き・削除しない。
- compare_preprocessing.pyは未追跡の保護対象。
- 既存の確率マップを変更しない。
- alpha_conversion_001の既存結果を保持。
- contamination_diagnostics_001の結果を保持。
- 前処理方式・閾値・最終アルファ方式は未確定。
- 物理的な毛髪透過率としてsoftmax確率を解釈しない。

## 10. 次回の開始手順

まずGit状態とHEADを確認する。

次に既存のアルファマップと診断結果を確認する。

その後、Spatial Mask Cleanupの設計と検証に進む。

ユーザーの実行結果を確認してから次の操作を提示する。
