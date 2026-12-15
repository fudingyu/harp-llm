# 实验 11 远端轮询:每 5 分钟看一次进度,见到 DONE 计数=1 就退出(最多 5.5 小时)
$log = "C:\MyData\Development\ZCode\harp-llm\out_e11_poll.log"
$vps = "C:\MyData\Development\ZCode\harp-llm\vps"
$deadline = (Get-Date).AddMinutes(330)
while ((Get-Date) -lt $deadline) {
    $stamp = (Get-Date).ToString("HH:mm:ss")
    $cmd = "cd /root/harpll_cot_env && (tail -1 out_e11/trainA.log 2>/dev/null); " +
           "(tail -1 out_e11/evalA.log 2>/dev/null); " +
           "(tail -1 out_e11/trainC.log 2>/dev/null); " +
           "(tail -1 out_e11/evalC.log 2>/dev/null); " +
           "(tail -1 out_e11/trainB.log 2>/dev/null); " +
           "(tail -1 out_e11/evalB.log 2>/dev/null); " +
           "(ls out_e11/*_DONE 2>/dev/null | wc -l)"
    $out = & python "$vps\vps_run.py" --timeout 90 $cmd 2>&1 | Out-String
    "$stamp`n$out" | Out-File -Append -Encoding utf8 $log
    # wc -l 的裸 "1" 行 = DONE 文件存在(命令行回显里不会出现单独的 1)
    if ($out -match '(?m)^1\r?$') { break }
    Start-Sleep -Seconds 300
}
"POLL_EXIT $(Get-Date -Format o)" | Out-File -Append -Encoding utf8 $log
