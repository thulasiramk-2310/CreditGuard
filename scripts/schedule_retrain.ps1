# Register the weekly automated retraining job in Windows Task Scheduler.
#
#   powershell -ExecutionPolicy Bypass -File scripts\schedule_retrain.ps1            # register
#   powershell -ExecutionPolicy Bypass -File scripts\schedule_retrain.ps1 -RunNow    # register + run once
#   powershell -ExecutionPolicy Bypass -File scripts\schedule_retrain.ps1 -Remove    # unregister
#
# Runs every Sunday at 02:00 as the current user. If the laptop is off or
# asleep then, it runs at the next opportunity (StartWhenAvailable). Below-normal
# priority and a 6-hour limit keep a retrain from taking over the machine.
# The data license keeps training data on this machine, so the job runs here.
param([switch]$Remove, [switch]$RunNow, [string]$Day = "Sunday", [string]$At = "02:00")

$name = "CreditGuard-AutoRetrain"
if ($Remove) {
    Unregister-ScheduledTask -TaskName $name -Confirm:$false
    "removed $name"
    return
}
$cmd = Join-Path $PSScriptRoot "run_auto_retrain.cmd"
$action = New-ScheduledTaskAction -Execute "cmd.exe" -Argument "/c `"$cmd`""
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek $Day -At $At
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -Priority 7 `
    -ExecutionTimeLimit (New-TimeSpan -Hours 6) -MultipleInstances IgnoreNew `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Settings $settings `
    -Description "CreditGuard: weekly drift check, retrain, promote and ship (src.pipelines.auto_retrain)" `
    -Force | Out-Null
$task = Get-ScheduledTask -TaskName $name
"registered $name ($Day $At): $($task.State)"
if ($RunNow) { Start-ScheduledTask -TaskName $name; "started $name" }
