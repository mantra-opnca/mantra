$m = 'validation/large_scale/fixtures/sparse_multidose_study_initial.model.json'
$e = 'validation/large_scale/fixtures/sparse_multidose_study.events.json'
foreach ($a in @('--threads 1', '--threads 20', '--threads 20 --lanes 8')) {
    $argv = @('fit', $m, $e) + $a.Split(' ') + @('--output', 'validation\accelerator_spike\fit.json')
    $t = (Measure-Command { & target\release\mantra.exe @argv 2>$null | Out-Null }).TotalSeconds
    Write-Output ("{0} : {1:N2} s exit {2}" -f $a, $t, $LASTEXITCODE)
}
