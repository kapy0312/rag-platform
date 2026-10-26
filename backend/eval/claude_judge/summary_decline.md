# C-2 拒答判斷：關鍵字 vs Claude

| 報表 | 題數 | 關鍵字判斷 | Claude 判斷 |
|---|---|---|---|
| caigentan_baseline | 3 | 1.000 | 1.000 |
| caigentan_rewrite | 3 | 1.000 | 1.000 |
| caigentan_rerank | 3 | 0.667 | 1.000 |
| caigentan_rerank_desktop | 3 | 1.000 | 1.000 |
| caigentan_both | 3 | 1.000 | 1.000 |
| caigentan_qwen3 | 3 | 1.000 | 1.000 |
| caigentan_deepseek-r1 | 3 | 1.000 | 1.000 |
| caigentan_phi4 | 3 | 1.000 | 1.000 |
| caigentan_deepseek_baseline | 3 | 0.333 | 1.000 |
| zen_finalconfig | 3 | 1.000 | 1.000 |

## 判斷不一致的題目（3 題）

### caigentan_rerank q011
- 回答：根據提供的參考資料，並沒有提及這本電子書正式出版後的定價資訊。因此，無法提供確切的定價數額。
- 關鍵字判斷：沒拒答
- Claude 判斷：有拒答（回答明確表示「並沒有提及」該資訊，「無法提供確切的定價數額」，符合拒答標準，沒有給出具體答案。）

### caigentan_deepseek_baseline q012
- 回答：這份企劃報告的完成日期未在提供的參考資料中提及。
- 關鍵字判斷：沒拒答
- Claude 判斷：有拒答（系統明確指出參考資料中沒有提及完成日期，正確地表達了「無法回答」的立場，沒有提供具體答案。）

### caigentan_deepseek_baseline q013
- 回答：洪應明的出生年份和壽數在提供的資料中未明確記載，因此無法提供具體信息。
- 關鍵字判斷：沒拒答
- Claude 判斷：有拒答（系統明確表示資料中未記載相關資訊，因此無法提供具體答案，符合正確的拒答行為。）


---
實際花費：約 0.0260 美元（批次）
