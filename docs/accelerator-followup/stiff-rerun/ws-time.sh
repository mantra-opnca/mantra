# one thread, arms alternating, least of the repeats; run 1 smoke, then three whole runs of both binaries
S=$1; cd $S/cost || exit 9
echo "start $(date +%T) $(uptime)"
$S/kept/whole_step_cost.bin --time --points 4 --repeats 2 tmdd-4 || exit 1
echo "SMOKE DONE $(date +%T)"
for run in 1 2 3; do for b in whole_step static_order; do for m in tmdd-4 cascade-25 binding-22; do
 echo "== run $run $b $m $(date +%T)"; $S/kept/${b}_cost.bin --time --points 32 --repeats 12 $m | grep -E "seconds|probe's|program:|loosest"
done; done; [ $SECONDS -gt 480 ] && { echo "TIME LIMIT after run $run"; break; }; done
echo "end $(date +%T) $(uptime)"
