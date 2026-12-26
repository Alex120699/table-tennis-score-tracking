# Crea los accesos directos "Spinline" en el escritorio y en el menu Inicio
# (desde el menu Inicio tambien aparece al buscar). Se puede volver a ejecutar sin problema.
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$launcher = Join-Path $root 'lanzar.ps1'
$icon = Join-Path $root 'static\app.ico'
$shell = New-Object -ComObject WScript.Shell
$places = @([Environment]::GetFolderPath('Desktop'), (Join-Path ([Environment]::GetFolderPath('Programs')) ''))
foreach ($dir in $places) {
    $link = $shell.CreateShortcut((Join-Path $dir 'Spinline.lnk'))
    $link.TargetPath = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
    $link.Arguments = '-NoProfile -ExecutionPolicy Bypass -File "' + $launcher + '"'
    $link.WorkingDirectory = $root
    $link.WindowStyle = 7  # minimizada: la ventana del servidor no estorba
    $link.Description = 'Abre la aplicacion de analisis de partidos'
    if (Test-Path $icon) { $link.IconLocation = $icon }
    $link.Save()
    Write-Host "Acceso creado: $($link.FullName)"
}
