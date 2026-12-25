$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $false
Push-Location $PSScriptRoot
try {
    $composeOutput = & docker compose down 2>&1
    $composeExitCode = $LASTEXITCODE
    $composeOutput | ForEach-Object { Write-Host $_ }
    if ($composeExitCode -ne 0) {
        throw "Docker Compose could not stop the stack."
    }
    Write-Host "Services stopped. Named data volumes were preserved."
}
finally {
    Pop-Location
}
