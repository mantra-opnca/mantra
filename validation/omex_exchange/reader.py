#!/usr/bin/env python3
"""An independent reader of a COMBINE archive's SED-ML (issue #329, `docs/exchange.md`).

It shares no code with MANTRA: libcombine opens the archive and finds its master file, libsedml
reads the SED-ML Level 1 Version 5 document (any error it logs is reported), libsbml applies
each model change to the SBML document as its XPath target states, and libroadrunner solves
each task. A uniform time course runs from its initial time to its output start, then reports
its grid; a steady state runs roadrunner's steady-state solver with conserved-moiety analysis
on. Every time course is solved by roadrunner's CVODE in its BDF (stiff) mode, whatever the
archive's KiSAO term, at the relative and absolute tolerances the archive states (KISAO:0000209,
KISAO:0000211). A construct outside what this reader handles is refused by name in the output,
never guessed.

    reader.py ARCHIVE OUTPUT.json
"""

import json
import re
import sys
import tempfile
import zipfile
from pathlib import Path

import libcombine
import libsbml
import libsedml
import roadrunner

TARGET = re.compile(
    r"^/sbml:sbml/sbml:model/sbml:listOf(Parameters|Species|Compartments)/"
    r"sbml:(parameter|species|compartment)\[@id='([A-Za-z_][A-Za-z0-9_]*)'\](/@(value|initialAmount|initialConcentration|size))?$"
)


def target(text):
    match = TARGET.match(text)
    if not match:
        raise ValueError(f"the target {text!r} is outside what this reader handles")
    return match.group(2), match.group(3), match.group(5)


def model_text(directory, model):
    sbml = libsbml.readSBMLFromFile(str(directory / model.getSource()))
    if sbml.getNumErrors(libsbml.LIBSBML_SEV_ERROR) + sbml.getNumErrors(libsbml.LIBSBML_SEV_FATAL):
        raise ValueError(f"{model.getSource()} does not read: {sbml.getErrorLog().toString()}")
    for k in range(model.getNumChanges()):
        change = model.getChange(k)
        if change.getTypeCode() != libsedml.SEDML_CHANGE_ATTRIBUTE:
            raise ValueError(f"the change {change.getElementName()} is outside what this reader handles")
        kind, sid, attribute = target(change.getTarget())
        value = float(change.getNewValue())
        element = {
            "parameter": sbml.getModel().getParameter,
            "species": sbml.getModel().getSpecies,
            "compartment": sbml.getModel().getCompartment,
        }[kind](sid)
        if element is None:
            raise ValueError(f"the change targets {kind} {sid}, which the model does not declare")
        setter = {
            "value": "setValue",
            "size": "setSize",
            "initialAmount": "setInitialAmount",
            "initialConcentration": "setInitialConcentration",
        }[attribute]
        if getattr(element, setter)(value) != libsbml.LIBSBML_OPERATION_SUCCESS:
            raise ValueError(f"the change of {kind} {sid}'s {attribute} did not apply")
    return libsbml.writeSBMLToString(sbml)


def selection(variable):
    if variable.isSetSymbol():
        if variable.getSymbol() != "urn:sedml:symbol:time":
            raise ValueError(f"the symbol {variable.getSymbol()} is outside what this reader handles")
        return "time"
    _, sid, attribute = target(variable.getTarget())
    if attribute:
        raise ValueError("a variable targeting an attribute is outside what this reader handles")
    return sid


def parameters(algorithm):
    out = {}
    for k in range(algorithm.getNumAlgorithmParameters()):
        p = algorithm.getAlgorithmParameter(k)
        out[p.getKisaoID()] = p.getValue()
    return out


def run_task(directory, document, task, selections):
    model = document.getModel(task.getModelReference())
    simulation = document.getSimulation(task.getSimulationReference())
    r = roadrunner.RoadRunner(model_text(directory, model))
    algorithm = simulation.getAlgorithm()
    given = parameters(algorithm)
    if simulation.getTypeCode() == libsedml.SEDML_SIMULATION_UNIFORMTIMECOURSE:
        r.setIntegrator("cvode")
        integrator = r.getIntegrator()
        integrator.setValue("stiff", True)
        if "KISAO:0000209" in given:
            integrator.setValue("relative_tolerance", float(given["KISAO:0000209"]))
        if "KISAO:0000211" in given:
            integrator.setValue("absolute_tolerance", float(given["KISAO:0000211"]))
        integrator.setValue("maximum_num_steps", 1000000)
        start = simulation.getInitialTime()
        output_start = simulation.getOutputStartTime()
        end = simulation.getOutputEndTime()
        steps = simulation.getNumberOfSteps()
        r.timeCourseSelections = ["time"] + [s for s in selections if s != "time"]
        if output_start > start:
            r.simulate(start, output_start, 2)
        result = r.simulate(output_start, end, steps + 1)
        columns = {name: list(map(float, result[:, k])) for k, name in enumerate(r.timeCourseSelections)}
        return {s: columns[s] for s in selections}, {"integrator": "cvode (BDF)", "terms": given,
                                                    "algorithm": algorithm.getKisaoID()}
    if simulation.getTypeCode() == libsedml.SEDML_SIMULATION_STEADYSTATE:
        r.conservedMoietyAnalysis = True
        if "KISAO:0000486" in given:
            r.steadyStateSolver.setValue("maximum_iterations", int(float(given["KISAO:0000486"])))
        r.steadyState()
        return {s: [float(r[s])] for s in selections}, {"solver": r.steadyStateSolver.getName(),
                                                       "terms": given, "algorithm": algorithm.getKisaoID()}
    raise ValueError(f"the simulation {simulation.getElementName()} is outside what this reader handles")


def main(archive, output):
    archive = Path(archive)
    combine = libcombine.CombineArchive()
    if not combine.initializeFromArchive(str(archive)):
        raise SystemExit(f"{archive} does not open as a COMBINE archive")
    master = combine.getMasterFile()
    entries = [combine.getEntry(k).getLocation() for k in range(combine.getNumEntries())]
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        with zipfile.ZipFile(archive) as z:
            z.extractall(work)
        location = master.getLocation().removeprefix("./")
        document = libsedml.readSedMLFromFile(str(work / location))
        log = document.getErrorLog()
        messages = [log.getError(k).getMessage().strip() for k in range(log.getNumErrors())
                    if log.getError(k).getSeverity() >= libsedml.LIBSEDML_SEV_ERROR]
        reports, runs, refusals = {}, {}, []
        for k in range(document.getNumOutputs()):
            out = document.getOutput(k)
            if out.getTypeCode() != libsedml.SEDML_OUTPUT_REPORT:
                refusals.append(f"output {out.getId()}: only reports are read")
                continue
            sets = [out.getDataSet(j) for j in range(out.getNumDataSets())]
            generators = [document.getDataGenerator(s.getDataReference()) for s in sets]
            try:
                tasks = set()
                for g in generators:
                    if g.getNumVariables() != 1 or libsedml.formulaToString(g.getMath()) != g.getVariable(0).getId():
                        raise ValueError(f"the data generator {g.getId()} is not one variable")
                    tasks.add(g.getVariable(0).getTaskReference())
                if len(tasks) != 1:
                    raise ValueError("a report over several tasks is outside what this reader handles")
                task = document.getTask(tasks.pop())
                if task.getTypeCode() != libsedml.SEDML_TASK:
                    raise ValueError("a repeated task is outside what this reader handles")
                wanted = [selection(g.getVariable(0)) for g in generators]
                values, how = run_task(work, document, task, wanted)
                reports[out.getId()] = {s.getLabel(): values[w] for s, w in zip(sets, wanted)}
                runs[out.getId()] = how
            except (ValueError, RuntimeError) as error:
                refusals.append(f"output {out.getId()}: {error}")
    Path(output).write_bytes(json.dumps({
        "reader": {
            "libroadrunner": roadrunner.__version__,
            "libsedml": libsedml.getLibSEDMLDottedVersion(),
            "libsbml": libsbml.getLibSBMLDottedVersion(),
            "libcombine": libcombine.getLibCombineDottedVersion(),
        },
        "entries": entries,
        "master": master.getLocation(),
        "sedml_level_version": [document.getLevel(), document.getVersion()],
        "sedml_errors": messages,
        "reports": reports,
        "runs": runs,
        "refusals": refusals,
    }, indent=1).encode())


if __name__ == "__main__":
    main(*sys.argv[1:3])
