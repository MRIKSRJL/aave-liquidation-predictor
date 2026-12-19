$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Desktop = [Environment]::GetFolderPath("Desktop")
$ShortcutPath = Join-Path $Desktop "Aave Liquidation Predictor.lnk"
$Icon = Join-Path $Root "assets\app.ico"
$Exe = Join-Path $Root "dist\AaveLiquidationPredictor.exe"
$LocalExe = Join-Path $Root "AaveLiquidationPredictor.exe"

$Wsh = New-Object -ComObject WScript.Shell
$Shortcut = $Wsh.CreateShortcut($ShortcutPath)
$Shortcut.WorkingDirectory = $Root
$Shortcut.WindowStyle = 1
$Shortcut.Description = "Aave Liquidation Predictor"

if (Test-Path $LocalExe) {
    $Shortcut.TargetPath = $LocalExe
} elseif (Test-Path $Exe) {
    $Shortcut.TargetPath = $Exe
} else {
    $Pythonw = Join-Path $Root ".venv\Scripts\pythonw.exe"
    if (-not (Test-Path $Pythonw)) {
        $PythonwCmd = Get-Command pythonw -ErrorAction SilentlyContinue
        if ($PythonwCmd) {
            $Pythonw = $PythonwCmd.Source
        } else {
            $Pythonw = (Get-Command python).Source
        }
    }
    $Shortcut.TargetPath = $Pythonw
    $Shortcut.Arguments = "`"$Root\desktop_app.py`""
}

if (Test-Path $Icon) {
    $Shortcut.IconLocation = $Icon
}
$Shortcut.Save()
Write-Host "Raccourci créé : $ShortcutPath"
