-- Hooks for the Slurm site of validation/remote_execution (issue #189, Stage 4), API 1: the
-- manager's id read from sbatch's default answer, and squeue's state codes read as states.
api_version = 1

function parse_submit(stdout, stderr)
  return string.match(stdout, "Submitted batch job (%d+)")
end

local states = {
  PD = "queued", CF = "queued",
  R = "running", CG = "running",
  CD = "ended", F = "ended", CA = "ended", TO = "ended", NF = "ended", OOM = "ended",
}

function map_status(raw)
  local code = string.match(raw, "^%s*(%S+)")
  if code == nil then return "absent" end
  return states[code] or "unknown"
end

function environment(job)
  return { "export MANTRA_SITE_JOB=" .. job.job_id }
end
