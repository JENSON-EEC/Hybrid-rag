$ErrorActionPreference = "Stop"
$checks = @(
    @{ Name = "Frontend"; Url = "http://localhost:3000" },
    @{ Name = "FastAPI"; Url = "http://localhost:8000/health" },
    @{ Name = "Qdrant"; Url = "http://localhost:6333/readyz" }
)

foreach ($check in $checks) {
    try {
        $response = Invoke-WebRequest -Uri $check.Url -TimeoutSec 5
        Write-Host "$($check.Name): HTTP $([int]$response.StatusCode)"
    }
    catch {
        Write-Host "$($check.Name): not ready ($($_.Exception.Message))" -ForegroundColor Yellow
    }
}
