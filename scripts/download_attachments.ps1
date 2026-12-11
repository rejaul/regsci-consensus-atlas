# Download Regulations.gov comment attachments for regsci-consensus-atlas.
# Run in Windows PowerShell on your own machine:  .\download_attachments.ps1
# Saves files to .\regsci_attachments\<docket>\<target_name>; skips files already present.
$ErrorActionPreference = "Continue"
$rows = Import-Csv ".\attachment_manifest.csv"
$ok = 0; $fail = 0
foreach ($r in $rows) {
    $dir = Join-Path ".\regsci_attachments" $r.docket_id
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $out = Join-Path $dir $r.target_name
    if (Test-Path $out) { $ok++; continue }
    try { Invoke-WebRequest -Uri $r.url -OutFile $out -UseBasicParsing; $ok++ }
    catch { Write-Warning "failed: $($r.url) - $($_.Exception.Message)"; $fail++ }
    Start-Sleep -Milliseconds 500
}
Write-Host "done: $ok ok, $fail failed"
