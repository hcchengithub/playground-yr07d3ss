# ChatLKK CLI `ai-export` / `ai-import` 使用手冊

**適用版本：** `ChatLKK CLI v2.1.2-dev`（Phase 0：離線 SQLite 打包匯出與唯讀掛載檢視）  
- **完整使用手冊：** [user-guide.md](user-guide.md)
- **指令速查表：** [command-reference.md](command-reference.md)
- **設計理念：** [shared-session-memory.md](shared-session-memory.md)

---

## 第 1 章：設計定位與核心概念

### 為什麼需要 `ai-export` 與 `ai-import`？

在工程測試現場（例如 **UUD / SUT 測試機台** 或尚未接通雲端服務的實驗室），測試單位（QA / TE / PE）與研發端（RD）之間最常見的交接方式就是 **Bug Report 附件**。

透過 `ai-export` 與 `ai-import`，你可以直接把本機 `~/.chatlkk/db/ai-diagnostics.sqlite3` 裡完整的、未經摘要刪減的第一手工作記錄（對話、工具呼叫、輸出與完整 timeline）打包成**單一、自給自足的 `.sqlite3` 檔案**附在 Bug Report 裡；RD 端拿到檔案後，不需要寫入或污染自己的主資料庫，就能以**唯讀掛載（Read-only Mount）**方式直接檢視現場、旁白提問，甚至分岔（`ai-fork`）接續除錯。

```mermaid
flowchart LR
    UUD["UUD / 測試機台<br/>ai-diagnostics.sqlite3"] -- "ai-export<br/>(--since / sessions / --all)" --> Pkg["單一 .sqlite3 附件<br/>(無 -wal/-shm 殘留)"]
    Pkg -. "附在 Bug Report 交接" .-> Mount["RD 電腦：ai-import &lt;path&gt;<br/>(唯讀掛載，不改動原檔)"]
    Mount -- "ai-sessions / ai-status<br/>with-timeline / ai-use / aside:" --> Inspect["檢視現場與唯讀提問<br/>(本機主 DB 零污染)"]
    Inspect -- "需要繼續對話除錯：ai-fork" --> LocalFork["本機主 DB 建立 fork_*<br/>繼續執行 ai:"]
    Inspect -- "檢視完畢：ai-import off" --> Restore["切回本機主 DB"]
```

### 核心設計原則

1. **原貌無損（Lossless）**：匯出階段不做額外的自動去敏或內容摘要加工，完整保留原始錯誤碼、hex、log 與工具輸出，避免誤殺除錯關鍵資訊。
2. **單一自給自足檔案**：匯出完成前會自動切換為 `DELETE` journal mode 並清理暫存檔，確保產出的 `.sqlite3` 沒有 `-wal` / `-shm` 伴隨檔，且通過 `PRAGMA foreign_key_check` 完整性檢查。
3. **唯讀掛載零污染**：`ai-import` **不會把別人的紀錄寫入你的 `~/.chatlkk/db/ai-diagnostics.sqlite3`**，也不會修改外部 `.sqlite3` 檔案本身（byte-for-byte 維持原狀）。

---

## 第 2 章：`ai-export` 完整手冊（打包與匯出）

> **在 `chat>` 模式使用時，請在最前面加上 `/`（例如 `/ai-export --since 3d`）；在 Forth 模式（`>`）或 `chatlkk -e` 中則直接輸入 `ai-export`。**

若不帶任何參數執行 `ai-export`，會印出簡明用法說明，不會產生檔案。

### 三種匯出範圍模式

#### 模式一：時間區間匯出（最常用於 UUD / SUT 現場）

在 UUD/SUT 連續跑幾天的測試中，一個 Bug 往往橫跨多次重開機或當機，包含多個 `runtimes`、多個 `local_*` session，以及期間產生的 `fork_*`、`aside_*` 與 `subagent_*` 紀錄。時間區間匯出會將該時段內的所有記錄一次完整打包：

```text
chat> /ai-export --since 3d
chat> /ai-export --since 12h -o D:\bugs\bsod-12h.sqlite3
chat> /ai-export --from 2026-11-25 --to 2026-11-28 -o D:\bugs\repro.sqlite3
```

- **`--since <duration|timestamp>`**：支援相對時間單位 `m`（分鐘）、`h`（小時）、`d`（天）、`w`（週），例如 `30m`、`12h`、`3d`、`1w`；也支援 ISO 日期／時間（如 `2026-11-25` 或 `2026-11-25T08:00:00`）。
- **`--from <date|timestamp>` / `--to <date|timestamp>`**：
  - 未帶時區的時間字串一律視為**本機時區**並自動換算為 UTC 比對資料庫。
  - 若 `--to` 只給日期（例如 `--to 2026-11-28`），會自動涵蓋至當天本機時間 `23:59:59.999999`（包含整天）。
  - 不可同時混用 `--since` 與 `--from`。
- **自動補齊關聯**：若區間內包含 `fork_*` 分支，會自動向前追溯並納入所需的祖先 turns，確保對方拿到檔案後能完整重播對話脈絡。

#### 模式二：指定單一或多個 Session 匯出

當你只想分享特定一筆或多筆調查對話時，可以直接指定 session 編號（對應最近一次 `ai-sessions` 清單）、完整 ID、唯一字尾，或是 `current`（目前作用中的 session）：

```text
chat> /ai-export current -o D:\bugs\current-session.sqlite3
chat> /ai-export 1 -o D:\bugs\latest.sqlite3
chat> /ai-export local_a1b2c3d4e5f67890 local_1122334455667788 -o D:\bugs\two-sessions.sqlite3
chat> /ai-export fork_9988776655443322 -o D:\bugs\fork-branch.sqlite3
```

- 支援匯出 `local_*`、`fork_*`、`aside_*` 與 `subagent_*`。
- **自動包含祖先分支（Fork Closure）**：匯出 `fork_*` 時，會自動沿著 `forked_from` 與 `forked_up_to_turn_id` 把母版祖先 turns 一併打包進匯出檔。
- **自動包含子代理（Subagent Closure）**：若指定的 session 中某個 turn 曾透過 `subagent:` 委派子代理，系統會透過 `parent_turn_id` 自動把相關子代理 turns 一併打包。

#### 模式三：整庫熱備份快照（`--all` / `--full`）

適合 UUD 專用測試機直接整包帶走完整資料庫：

```text
chat> /ai-export --all -o D:\bugs\uud-full-snapshot.sqlite3
```

- 底層使用 SQLite 原生 online backup API（`sqlite3.Connection.backup()`），即使 ChatLKK CLI 正在運作、資料庫處於 WAL 模式也能安全熱備份。
- `--all` / `--full` 不可與 `--since`、`--from`、`--to` 或 session 選擇器混用。

---

### 輸出路徑、命名與保護規則

| 選項／行為 | 說明 |
| :--- | :--- |
| **`-o <path>` / `--output <path>`** | 指定輸出檔案路徑；若路徑含空白請用雙引號包住，例如 `-o "D:\My Bugs\uud 3d.sqlite3"`。若指定的是**已存在的資料夾**，會自動在該資料夾內產生預設檔名。 |
| **省略 `-o`** | 在目前工作目錄自動產生 `chatlkk-export-<scope>-<YYYYMMDD-HHMMSS>.sqlite3`。 |
| **防覆蓋保護與 `--force`（`-f`）** | 若目標檔案已存在，預設會拒絕覆蓋並報錯；加上 `--force`（或 `-f`）才允許覆蓋。 |
| **禁止覆蓋來源檔** | 無論是否加 `--force`，一律禁止將輸出路徑設為來源資料庫本身。 |
| **原子寫入** | 寫入期間使用暫存檔，通過完整性檢查並轉為 `DELETE` journal mode 後才以原子操作移至目標路徑，避免中途中斷留下毀損檔案。 |

### 程式化呼叫：`(ai-export)` 與安全屬性

在 Forth 腳本或非互動命令中，可以使用堆疊版 `(ai-export)`（接受 Python `dict`，回傳結果 `dict`）：

```forth
<py>
vm.push({
    "mode": "time",
    "since": "3d",
    "output": r"D:\bugs\uud-3d.sqlite3",
    "force": True,
})
</py>
(ai-export) . cr
```

- **可用鍵值**：`mode`（`"full"` / `"time"` / `"sessions"`）、`sessions`（list 或字串）、`since`、`from_time`、`to_time`、`output`、`force`。
- **回傳欄位**：`path`、`mode`、`runtimes`、`sessions`、`turns`、`timeline`、`contents`、`session_counts`、`machines`、`size_bytes`。
- **安全屬性（`safe=False`）**：因為 `ai-export` 會在磁碟寫出檔案，標記為 `safe=False`。**真人使用者在 `chat>` / `>` 直接下指令不會跳出核准提示**；只有當 AI 主動嘗試透過工具呼叫時，才會觸發互動式安全核准把關。

---

## 第 3 章：`ai-import` 與 `ai-unmount` 完整手冊（唯讀掛載）

### 基本掛載、查詢與卸載

```text
chat> /ai-import D:\bugs\uud-3d.sqlite3          \ 掛載外部 .sqlite3（唯讀）
chat> /ai-import "D:\My Bugs\uud 3d.sqlite3"     \ 路徑含空白請加雙引號
chat> /ai-import                                 \ 無參數：查看目前掛載狀態
chat> /ai-import off                             \ 卸載並切回本機主資料庫
chat> /ai-unmount                                \ 同 ai-import off
```

掛載成功後，畫面會立即顯示該資料庫的摘要資訊：
- 檔案路徑與 SQLite schema 版本（支援 v1～v4 舊版資料庫唯讀檢視）
- 來源機器識別（`Machines: <HOSTNAME>-<MachineGuid>`）
- 各類 session 統計（`local`、`fork`、`aside`、`subagent`）
- 記錄筆數（`runtimes`、`turns`、`timeline`）與時間跨度（`Time span`）

### 掛載期間各指令行為一覽表

| 指令 | 掛載外部 `.sqlite3` 時的行為 | 是否寫入外部檔 | 是否寫入本機主 DB |
| :--- | :--- | :---: | :---: |
| **`ai-sessions`** | 頂端顯示 `[Mounted read-only: <path>]`，列出外部 DB 內的 `local_*` sessions | 否 | 否 |
| **`ai-status [<id>]`** | 顯示外部 session 詳情，並額外列出 `Mounted DB:` 與 `Machine:` 來源資訊 | 否 | 否 |
| **`ai-session-context`** / **`with-timeline`** / **`ai-distill`** | 從外部 DB 重建完整對話與工具呼叫時間線 | 否 | 否 |
| **`ai-use <id>`** | 將外部 session 的對話脈絡載入記憶體，並標記為唯讀來源 | 否 | 否 |
| **`aside: <問題>`** | 以唯讀方式借用已載入的外部脈絡向 AI 提問（結果僅記為本機 `aside_*`） | 否 | 僅記 `aside_*` |
| **`ai: <問題>`**（直接送出） | **主動攔截並提示**：請改用 `aside:` 旁白提問，或先執行 `ai-fork` 分岔至本機再繼續 | 否 | 否 |
| **`ai-fork [<id>]`** | 在**你的本機主 DB** 建立全新的 `fork_<16-hex>` 分支（記錄 `forked_from` 與 `mounted_db_path`），解除唯讀鎖定，之後即可自由使用 `ai:` 接續除錯 | 否 | 僅記本機 `fork_*` |
| **`(ai-cleanup)`** | **拒絕執行**：防止誤刪唯讀外部資料庫內容（需先 `ai-import off`） | 否 | 否 |
| **`ai-new`** | 清除目前載入的外部脈絡與唯讀鎖定，下一則提問回到本機開啟全新 `local_*` | 否 | 否 |
| **`ai-export ...`** | 可對「已掛載的外部 DB」再切出更小的子集重新匯出（例如從整庫快照只抽出一筆 session） | 否 | 否 |

> **為什麼直接 `ai:` 會被攔截？**  
> 因為外部 DB 是唯讀的，若允許直接送出 `ai:`，新產生的 turn 會以對方的 `local_*` ID 寫進你的本機主資料庫，造成本機出現缺少前半段歷史的孤立對話。透過 `aside:`（單輪旁白）或 `ai-fork`（明確建立本機分支），可以讓「看別人的紀錄」與「自己的後續除錯」邊界永遠保持乾淨。

### 程式化呼叫：`(ai-import)` 與安全屬性

```forth
s" D:\bugs\uud-3d.sqlite3" (ai-import) . cr   \ 掛載並回傳 status dict
s" off" (ai-import) . cr                      \ 卸載並切回本機主 DB
```

- `(ai-import)`、`ai-import` 與 `ai-unmount` 皆為純唯讀切換狀態操作，標記為 `safe=True`。
- **唯讀分享資料夾相容性**：若 `.sqlite3` 位於唯讀網路磁碟機（SMB share）或唯讀媒體導致 SQLite 無法建立 `-shm`，系統會自動降級以 `mode=ro&immutable=1` 開啟，確保可正常檢視。

---

## 第 4 章：實戰端對端劇本（End-to-End Playbooks）

### 劇本 A：QA / TE 在 UUD 測試機打包 3 天 Bug Report

測試機這 3 天經歷了數次 BSOD 與重開機，準備提報 Bug：

```text
chat> /ai-export --since 3d -o D:\BugReports\TR-12345\uud-chatlkk-3d.sqlite3
```

（選用）在 PowerShell 用離線工具快速確認打包內容摘要：

```powershell
python tools/ai_diagnostics.py "D:\BugReports\TR-12345\uud-chatlkk-3d.sqlite3" summary
```

確認沒有 `-wal` / `-shm` 伴隨檔後，直接把 `uud-chatlkk-3d.sqlite3` 隨 OS/Driver log 一起附上 Bug Report。

---

### 劇本 B：RD 在台北檢視附件並接手除錯

1. **掛載附件並檢視有哪些 session**：
   ```text
   chat> /ai-import "D:\Downloads\TR-12345\uud-chatlkk-3d.sqlite3"
   chat> /ai-sessions
   chat> /ai-status 1
   ```
2. **檢視完整工具呼叫時間線（不切換目前對話）**：
   ```text
   chat> /with-timeline ai-session-context 1 ai-distill . cr
   ```
3. **載入脈絡並先用 `aside:` 旁白快速發問（完全不建立新 session）**：
   ```text
   chat> /ai-use 1
   chat> /aside: 整理當時在 UUD 上已經排除過哪些假設，以及最後卡在哪一個 IRP？
   ```
4. **決定正式接手繼續多輪實驗 → 用 `ai-fork` 分岔到本機主 DB**：
   ```text
   chat> /ai-fork
   chat> 幫我比對目前本機 repo 裡的 driver source，檢查剛才那個 IRP timeout 的路徑
   ```
5. **檢視完畢，卸載外部檔案回到自己的工作區**：
   ```text
   chat> /ai-import off
   chat> /ai-sessions
   ```

---

### 劇本 C：命令列非互動單行操作（`chatlkk -e`）

適合寫進自動化測試腳本或排程：

```powershell
# 1. 匯出最近 24 小時紀錄到指定路徑（若已存在則覆蓋）
chatlkk -e ai-export --since 24h -o D:\logs\daily.sqlite3 --force

# 2. 唯讀掛載外部檔案並把第 1 筆 session 的完整 timeline 輸出到文字檔
chatlkk -e : nokia2 ; s" D:\bugs\uud-3d.sqlite3" (ai-import) drop with-timeline ai-session-context 1 ai-distill . cr > timeline.txt
```

---

## 第 5 章：常見問題與錯誤排查（FAQ）

1. **`Export destination already exists ... (pass --force to overwrite)`**
   - 目標 `.sqlite3` 已存在。換一個檔名，或於指令末尾加上 `--force`。
2. **`Export destination cannot be the same file as the source database.`**
   - 輸出路徑指向了來源資料庫本身，請改存至其他路徑或檔名。
3. **`Active session is loaded from mounted read-only database (...). Use 'aside:' ... or run 'ai-fork' first...`**
   - 目前作用中的 session 來自唯讀掛載的外部檔案。若只是問單輪問題請用 `/aside: <問題>`；若要多輪接續除錯請先執行 `/ai-fork`（會在你自己的本機 DB 建立分支），或執行 `/ai-new` 開啟全新本機對話。
4. **`Cannot delete sessions while a read-only external database is mounted. Run 'ai-import off' first.`**
   - 掛載外部檔案期間禁止執行 `(ai-cleanup)`，請先 `/ai-import off` 切回本機主 DB 後再清理自己的舊 session。
5. **`Not a valid ChatLKK diagnostic database (missing tables: ...)`**
   - 指定的檔案不是有效的 ChatLKK SQLite 診斷資料庫（缺少 `runtimes`、`turns`、`timeline` 或 `contents` 核心資料表），請確認沒有選錯檔案。
6. **路徑含有空白怎麼辦？**
   - 在 `chat>` 或 Forth 互動指令中請使用雙引號包住路徑，例如 `/ai-import "D:\My Bugs\uud log.sqlite3"` 或 `/ai-export --since 3d -o "D:\My Bugs\out.sqlite3"`。

# The End

---


╭─ 🪄 ChatLKK ──────────────────────────────────────────────────────────── Columbus │ gpt-6-luna ──╮

  我在 IBDB 找到幾筆相近的 HTTPS Boot／BIOS 憑證案例。最值得先看的不是「已證明同一根因」的案例，而是它們提供了幾種不同的失敗方向：


  | Bug | 相似之處 | 舊 TR 記載的結論 |
  |---|---|---|
  | **PIMS-13889** | BIOS Setup 中 HTTPS 憑證更新失敗，和目前「匯入 CA 後驗證失敗」最接近 | TR 記載以更新 TOT code 修正；沒有足夠細節判斷 是否與目前 DCC 的匯入流程相同。 |
  | **PIMS-158138** | BIOS 手動上傳憑證後出現 HTTPS Boot 錯誤 | 根因欄寫的是 **KeyStore／Public Key 以及 server/client environment**，提示憑證儲存或兩端環境都值得檢查；記錄沒有再拆解具體哪一項。 |
  | **PIMS-290698** | 在 BIOS 加入 CA 憑證時顯示「Certificate has expired」 | 雖然症狀指向憑證過期，TR 最後記載的處置原因是 **Network Stack FV 功能引發副作用，因此延後該功能**。這提醒我們錯誤訊息不一定能直接代表根因就是憑證本身。 |
  | **PIMS-100068** | HTTPS Boot 透過 WLAN 失敗，涉及 X.509 CA 憑證 | TR 中的 Dell 備註建議測試憑證採 **RSA、大小最多 2 KB**；但這筆的根因欄是要求確認 WLAN 卡與 BIOS，不能把 2 KB 限制當成已確認的本案根因。 |
  | **PIMS-75957** | CA 已 provision 後，HTTPS Boot 仍無法取得 NBP | 根因是本機伺服器設定指南漏了 DHCP 步驟，說明有些表面上像憑證的 HTTPS Boot 失敗，實際也可能在 server／DHCP 設定。 |

  **對 PIMS-461570 的啟示：**先確認 CA 憑證的格式、大小、演算法、有效期限及匯入後是否能正確讀回；再確認 HTTPS Boot URL 的主機名稱與伺服器 憑證鏈是否能由該 CA 驗證。也要分清楚錯誤是**匯入當下就出現**，還是稍後真正連線／開機時才出現：前者較應優先檢查 DCC／BIOS 的憑證匯入與解析 ，後者則要把 server、憑證鏈與網路設定一起納入。

  這些是歷史案例提供的調查線索，**目前沒有證據能確認 PIMS-461570 和其中任何一筆是同一根因**。


╰──────────────────────────────────────────────────── ↑82.8k ↓1.1k (83.8k) · 2026-12-04 09:50:32 ──╯



  | bug_id | hubble2_id | customer | subject | last updated |
  |---|---|---|---|---|
  | PIMS-451418 | `ROSA_PIMS-451418_4PD0YS010001,4PD0YS01C001` | ROSA | FB_AMD_PRTS_FP8: Keyboard backlight and Caps lock LED will auto on then off during MS on AC Mode (FR: 2/2 Units, 2/5 Times) | 2026-12-03 16:17:35 |
  | PIMS-461570 | `ROSA_PIMS-461570_4PD0YC010001,4PD0YD010001,4PD0YE010001,4PD0YE01A001,4PD0YE01B001,4PD0YK010001` | ROSA | [Hotfix][Sustain][Slate 14 PTL] DCC_HttpBootProfile displays “Certificate Validation: Failed” after importing a CA certificate. | 2026-12-03 16:01:14 |
  | PIMS-461547 | `ROSA_PIMS-461547_4PD0YB01A001,4PD0YB01B001,4PD0YF010001,4PD0YG010001,4PD0YH010001,4PD0YJ010001,4PD0YJ01A001` | ROSA | [ES-SC-NPI] Multiple dongle with peripheral devices update FW Error via DDPM App | 2026-12-03 15:00:39 |
  | PIMS-461042 | `ROSA_PIMS-461042_4PD0YC010001,4PD0YD010001,4PD0YE010001,4PD0YE01A001,4PD0YE01B001,4PD0YK010001` | ROSA | [2701C1][Sustain][Yukon 14 PTL] Chipset2.0 SWB#93JN6 version cannot match on the DCU UI and DUP. (F/R: 2/2 units, 2/2 times) | 2026-12-03 14:59:16 |
  | PIMS-409561 | `ROSA_PIMS-409561_4PD0TC010001,4PD0TC01A001,4PD0TC01B001` | ROSA | [BIOS_Automation]: For the Service Tag, the Dock Type Name is also getting appended when the `/s /componentsvers` option is used in the CLI (Dock) | 2026-12-03 13:51:57 |

  | Date | generated_root_cause | root_cause | summary | Total |
  |---|---:|---:|---:|---:|
  | 2026-11-14 | 11 | 4 | 6 | 21 |
  | 2026-11-15 | 2 | 1 | 1 | 4 |
  | 2026-11-16 | 0 | 0 | 0 | 0 |
  | 2026-11-17 | 3 | 4 | 4 | 11 |
  | 2026-11-18 | 0 | 0 | 0 | 0 |
  | 2026-11-19 | 10 | 19 | 20 | 49 |
  | 2026-11-20 | 5 | 4 | 7 | 16 |
  | 2026-11-21 | 4 | 11 | 12 | 27 |
  | 2026-11-22 | 0 | 3 | 3 | 6 |
  | 2026-11-23 | 0 | 0 | 0 | 0 |
  | 2026-11-24 | 2 | 2 | 2 | 6 |
  | 2026-11-25 | 2 | 4 | 4 | 10 |
  | 2026-11-26 | 8 | 24 | 30 | 62 |
  | 2026-11-27 | 1 | 2 | 3 | 6 |
  | 2026-11-28 | 0 | 0 | 0 | 0 |
  | 2026-11-29 | 0 | 0 | 0 | 0 |
  | 2026-11-30 | 0 | 0 | 0 | 0 |
  | 2026-12-01 | 0 | 0 | 0 | 0 |
  | 2026-12-02 | 0 | 0 | 0 | 0 |
  | 2026-12-03 | 61 | 11 | 72 | 144 |
  | **Total** | **109** | **89** | **164** | **362** |


