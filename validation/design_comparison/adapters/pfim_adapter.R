# PFIM adapter for the design comparison (issue #49).
#
#   Rscript pfim_adapter.R TRANSLATION.json OUTPUT.json
#
# The same translation the PopED adapter reads, onto PFIM's library model
# `Linear1FirstOrderSingleDose_kaClV`, `LogNormal` parameters (PFIM's `omega` is the standard deviation
# of the random effect), and `Combined2` (`sd^2 = sigmaInter^2 + sigmaSlope^2 f^2`) or `Constant` (additive)
# error. PFIM reports its population FIM in its own parameterization: fixed effects `mu_*` natural,
# variances `omega^2_*`, residual standard deviations `sigma_*`. PFIM declares no IIV covariance in
# this model, so a translation with one is refused here, not approximated. When asked, it reports
# the optimized times of both of PFIM's continuous optimizers, `SimplexAlgorithm` and `PSOAlgorithm`.
suppressMessages({
  library(PFIM)
  library(jsonlite)
})
args <- commandArgs(trailingOnly = TRUE)
tr <- fromJSON(args[1], simplifyVector = TRUE)
omega <- tr$omega
if (any(omega[lower.tri(omega)] != 0)) stop("PFIM: the model has an IIV covariance; not translated")
parameters <- list(
  ModelParameter(name = "Cl", distribution = LogNormal(mu = as.double(tr$parameters$CL), omega = sqrt(omega[1, 1]))),
  ModelParameter(name = "V", distribution = LogNormal(mu = as.double(tr$parameters$V), omega = sqrt(omega[2, 2]))),
  ModelParameter(name = "ka", distribution = LogNormal(mu = as.double(tr$parameters$KA), omega = sqrt(omega[3, 3]))))
residual <- tr$residual
error <- if (residual$kind == "combined_normal") {
  list(Combined2(output = "RespPK", sigmaInter = residual$sigma_add, sigmaSlope = residual$sigma_prop))
} else if (residual$kind == "additive_normal") {
  list(Constant(output = "RespPK", sigmaInter = residual$sigma))
} else {
  stop("unsupported residual error: ", residual$kind)
}
model <- list(PKModel = "Linear1FirstOrderSingleDose_kaClV")
solver <- list(atol = 1e-12, rtol = 1e-12)
design_of <- function(times, constraints = list()) {
  arm <- Arm(name = "arm1", size = as.double(tr$group_size),
             administrations = list(Administration(outcome = "RespPK", timeDose = 0, dose = as.double(tr$dose))),
             samplingTimes = list(SamplingTimes(outcome = "RespPK", samplings = times)),
             samplingTimesConstraints = constraints)
  Design(name = "design1", arms = list(arm), numberOfArms = 1)
}

results <- list()
for (i in seq_len(nrow(tr$tasks))) {
  task <- tr$tasks[i, ]
  if (task$fim_type != "population") stop("PFIM task with FIM type ", task$fim_type)
  times <- as.double(unlist(task$times))
  ev <- run(Evaluation(name = task$id, modelFromLibrary = model, modelParameters = parameters,
                       modelError = error, outputs = list("RespPK"), designs = list(design_of(times)),
                       fimType = "population", odeSolverParameters = solver))
  F <- getFisherMatrix(ev)$fisherMatrix
  out <- list(labels = rownames(F), fim = unname(F), d_criterion = getDcriterion(ev),
              determinant = getDeterminant(ev))
  if (isTRUE(task$optimize)) {
    constraints <- list(SamplingTimeConstraints(outcome = "RespPK", initialSamplings = times,
      numberOfTimesByWindows = length(times), samplingsWindows = list(tr$horizon), minSampling = 1e-3))
    optimizers <- list(
      SimplexAlgorithm = list(pctInitialSimplexBuilding = 10, maxIteration = 2000, tolerance = 1e-12,
                              showProcess = FALSE),
      PSOAlgorithm = list(maxIteration = 300, populationSize = 50, personalLearningCoefficient = 2.05,
                          globalLearningCoefficient = 2.05, seed = as.double(task$seed), showProcess = FALSE))
    out$optimized <- list()
    for (name in names(optimizers)) {
      op <- run(Optimization(name = task$id, modelFromLibrary = model, modelParameters = parameters,
        modelError = error, optimizer = name, optimizerParameters = optimizers[[name]],
        designs = list(design_of(times, constraints)), fimType = "population", outputs = list("RespPK"),
        odeSolverParameters = solver))
      arm <- op@optimisationDesign[[2]]@designs[[1]]@arms[[1]]
      out$optimized[[name]] <- list(times = sort(as.numeric(arm@samplingTimes[[1]]@samplings)),
                                    d_criterion = getDcriterion(op), parameters = optimizers[[name]])
    }
  }
  results[[task$id]] <- out
}
output <- list(tool = "PFIM", version = as.character(packageVersion("PFIM")), r_version = R.version.string,
               settings = list(model = model$PKModel, ode_solver = solver, fim_type = "population"),
               results = results)
writeLines(toJSON(output, auto_unbox = TRUE, digits = NA, pretty = TRUE), args[2])
