$ErrorActionPreference = "Stop"
# Docker Desktop may print benign engine warnings to stderr. Handle native
# command success through LASTEXITCODE instead of PowerShell's stderr policy.
$PSNativeCommandUseErrorActionPreference = $false
Push-Location $PSScriptRoot
try {
    $envPath = Join-Path $PSScriptRoot ".env"
    if (-not (Test-Path -LiteralPath $envPath)) {
        Copy-Item -LiteralPath (Join-Path $PSScriptRoot ".env.example") -Destination $envPath
        Write-Warning "Created .env from .env.example. Add GROQ_API_KEY, then run this script again for chat and summaries."
    }

    if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
        throw "Docker CLI was not found. Install or start Docker Desktop, then reopen PowerShell."
    }

    # Start-Process streams Docker output directly to this terminal. This keeps
    # image pulls/builds visible and avoids PowerShell treating stderr warnings
    # from Docker Desktop as terminating errors.
    $composeProcess = Start-Process -FilePath "docker" -ArgumentList @("compose", "up", "--build", "-d") -NoNewWindow -Wait -PassThru
    if ($composeProcess.ExitCode -ne 0) {
        throw "Docker Compose could not start the stack. Check the build output above."
    }

    $statusProcess = Start-Process -FilePath "docker" -ArgumentList @("compose", "ps") -NoNewWindow -Wait -PassThru
    if ($statusProcess.ExitCode -ne 0) {
        throw "The stack started, but Docker Compose could not read its status."
    }
    Write-Host "Dashboard: http://localhost:3000"
    Write-Host "API docs:  http://localhost:8000/docs"
    Write-Host "Run .\check-stack.ps1 to check readiness."
}
finally {
    Pop-Location
}
