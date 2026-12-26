# Abre la aplicacion: arranca el servidor si no esta ya en marcha y abre el navegador.
# Lo usan los accesos directos del escritorio y del menu Inicio (crear_accesos.ps1).
# Cerrar esta ventana apaga el servidor.
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$url = 'http://127.0.0.1:5000'

function Test-Server {
    try { Invoke-WebRequest "$url/api/job" -UseBasicParsing -TimeoutSec 2 | Out-Null; return $true }
    catch { return $false }
}

if (Test-Server) {
    Start-Process $url
    exit
}

$Host.UI.RawUI.WindowTitle = 'Spinline - cierra esta ventana para apagar la aplicacion'
Write-Host 'Arrancando la aplicacion...'
$server = Start-Process -FilePath (Join-Path $root '.venv\Scripts\python.exe') -ArgumentList ('"' + (Join-Path $root 'app.py') + '"') `
    -WorkingDirectory $root -NoNewWindow -PassThru

$deadline = (Get-Date).AddSeconds(90)
while (-not (Test-Server)) {
    if ($server.HasExited -or (Get-Date) -gt $deadline) {
        Write-Host ''
        Write-Host 'La aplicacion no ha arrancado. Revisa el error de arriba.' -ForegroundColor Red
        Read-Host 'Pulsa Enter para cerrar'
        exit 1
    }
    Start-Sleep -Milliseconds 500
}
Start-Process $url
Write-Host ''
Write-Host "Aplicacion abierta en $url. Cierra esta ventana para apagarla." -ForegroundColor Green
$server.WaitForExit()
