# Run ONCE as Administrator: right-click > "Run with PowerShell" (accept the UAC prompt)
# Opens TCP 8501 only on the Tailscale adapter - LAN/Internet stay blocked.
if (-not ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    Start-Process powershell -Verb RunAs -ArgumentList "-ExecutionPolicy Bypass -File `"$PSCommandPath`""
    exit
}
$name = "SVV annotate 8501 (Tailscale only)"
Get-NetFirewallRule -DisplayName $name -ErrorAction SilentlyContinue | Remove-NetFirewallRule
New-NetFirewallRule -DisplayName $name -Direction Inbound -Action Allow -Protocol TCP -LocalPort 8501 -InterfaceAlias "Tailscale" | Out-Null
Write-Host "Da mo cong 8501 tren Tailscale." -ForegroundColor Green
Start-Sleep 3
