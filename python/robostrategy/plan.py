from datetime import datetime
import glob
import os
import shutil
import time

from astropy.time import Time
import fitsio
import numpy as np
import yaml

import coordio.time
from mugatu.fpsdesign import FPSDesign
import roboscheduler.cadence
import robostrategy.field as field
from robostrategy.targets import get_targets, target_dtype
import robostrategy.obstime as obstime

from sdssdb.peewee.sdss6db import database as db

def query_field(racen, deccen, field_id=999999, 
                cartons=[], cache=False, cacheDir=None, 
                observatory=None, clobber=False):
    """
    Query the targets for a given field and list of cartons.

    Parameters
    ----------
    racen : float
        Right ascension of the field center in degrees.
    deccen : float
        Declination of the field center in degrees.
    field_id : int, optional
        Identifier for the field. Default is 999999.
    cartons : list of dict, optional
        List of cartons to query. Each carton should be a dictionary with keys 'carton' and 'plan'.
    cache : bool, optional
        Whether to cache the results to disk. Default is False.
    cacheDir : str, optional
        Directory to store cached results. Required if cache is True.
    observatory : str
        Observatory name, 'APO' or 'LCO'
    clobber : bool, optional
        Whether to overwrite existing cached target file. Default is False.

    Returns
    -------
    targets : numpy structured array
        Array of targets for the specified field and cartons.

    """
    if observatory.upper() == "APO":
        radius = 1.49
        position_angle = 40.
    elif observatory.upper() == "LCO":
        radius = 0.95
        position_angle = 270.
    else:
        raise ValueError(f"Unknown observatory: {observatory}")

    assert len(cartons) > 0, "No cartons provided for query_field"
    if cache:
        assert cacheDir is not None, "cacheDir must be provided to cache files"
        if not os.path.exists(cacheDir):
            os.makedirs(cacheDir)
        elif os.path.isfile(f"{cacheDir}/{field_id}.fits") and not clobber:
            print(f"Reading cached targets for field {field_id} from {cacheDir}/{field_id}.fits")
            return fitsio.read(f"{cacheDir}/{field_id}.fits")

    nt = 0
    for carton in cartons:
        name = carton['carton']
        print(f"Counting targets in carton {name}")
        tmp_targets_file = f"{cacheDir}/{field_id}_{name}.fits"
        if os.path.exists(tmp_targets_file) == False:
            nt = nt + get_targets(carton=carton['carton'], version=carton['plan'],
                                  racen=racen, deccen=deccen, radius=radius,
                                  justcount=True)
        else:
            print("Counting from carton file {c}".format(c=tmp_targets_file))
            try:
                tmp_targets = fitsio.read(tmp_targets_file)
                nt += len(tmp_targets)
            except OSError as e:
                print(f"Error reading {tmp_targets_file}: {e}")

    targets = np.zeros(nt, dtype=target_dtype)

    nt = 0
    for carton in cartons:
        name = carton['carton']
        tmp_targets_file = f"{cacheDir}/{field_id}_{name}.fits"

        if os.path.exists(tmp_targets_file) == False:
            tmp_targets = get_targets(carton=carton['carton'], version=carton['plan'],
                                    racen=racen, deccen=deccen, radius=radius)
            if cache:
                fitsio.write(tmp_targets_file, tmp_targets, clobber=True)
        else:
            try:
                tmp_targets = fitsio.read(tmp_targets_file)
            except OSError as e:
                print(f"Error reading {tmp_targets_file}: {e}")
                tmp_targets = None

        if tmp_targets is None:
            continue

        assert len(tmp_targets) == len(np.unique(tmp_targets["rsid"])), f"Duplicate rsid in carton {name} for field {field_id}"

        tmp_targets["stage"] = carton["stage"]
        if "cadence" in carton:
            tmp_targets["cadence"] = carton["cadence"]
        if "up_prioritize" in carton:
            tmp_targets["priority"] -= carton["up_prioritize"]

        targets[nt:nt + len(tmp_targets)] = tmp_targets
        nt = nt + len(tmp_targets)

    assert len(targets) == len(np.unique(targets["rsid"])), f"Duplicate rsid for field {field_id}"

    if cache:
        fitsio.write(f"{cacheDir}/{field_id}.fits", targets, clobber=True)

    return targets


def writeValidation(path, result):
    """
    For now we'll write validation results to short files to collate later
    """
    with open(path, "w") as log:
        print(result, file=log)


def toggleFibers(cache_dir, field_id):
    rsfile = os.path.join(cache_dir, f"field_{field_id}.fits")
    outfile = os.path.join(cache_dir, f"field_{field_id}_toggled.fits")

    # cadence for robostrategy cadencelist
    rundir = os.path.dirname(cache_dir)
    cadfiles = glob.glob(os.path.join(rundir, "cadence*fits"))
    if len(cadfiles) > 0:
        print(f"Using cadence file {cadfiles[0]}")
        roboscheduler.cadence.CadenceList().fromfits(cadfiles[0])
    else:
        print("No cadence file found in {rundir}, using default test cadence".format(rundir=rundir))
        test_cads = os.getenv("ROBOSTRATEGY_DATA") + "/test_cadences.fits"
        roboscheduler.cadence.CadenceList().fromfits(test_cads)

    targs = fitsio.read(rsfile)
    assn = fitsio.read(rsfile, ext=2)

    switch = np.where((targs["category"] == "science") & (targs["fiberType"] == "APOGEE") 
                      & (assn["robotID"] > 0) & (["yso" in c for c in targs["carton"]]))

    # Ignorining equivrobotid, sciencerobotid as mugatu doesn't use them.
    # RS only uses them for accounting, I think. 


    f = fitsio.FITS(rsfile)
    hdr = f[0].read_header()
    racen = float(hdr['RACEN'])
    deccen = float(hdr['DECCEN'])
    pa = np.float32(hdr['PA'])
    observatory = hdr['OBS']
    n = datetime.now()
    targets = f['TARGET'].read()
    f = field.Field(racen=racen, deccen=deccen, pa=pa,
                    observatory=observatory.lower(), observe_epoch=n.strftime("%Y-%m-%d"),
                    field_cadence="bright_1x1")
    f._robot_locked = np.zeros((len(f.mastergrid.robotDict), 1), dtype=bool)
    f.exposure_locked = np.array([bool(x == 'True') for x in hdr['EXPLOCK'].split()])
    f.targets_fromarray(target_array=targets)

    collided = []
    passing = False
    while not passing:
        shutil.copyfile(rsfile, outfile)
        with fitsio.FITS(outfile, mode='rw') as fits:
            # Read existing image data from extension 1
            dat = fits[2].read()

            for i in switch[0]:
                if assn["robotID"][i] in collided:
                    continue
                old = targs["carton"][i]
                oid = targs["catalogid"][i]
                use = np.where((targs["catalogid"] == oid) & (targs["carton"] == old.replace("apogee", "boss")))[0]
                if len(use) != 1:
                    print(f"Could not find unique replacement for {oid} {old}, {np.where(targs['catalogid'] == oid)}")
                    continue
                try:
                    f.assign_robot_exposure(robotID=assn['robotID'][i],
                                            rsid=int(targs['rsid'][use][0]),
                                            iexp=0, reset_satisfied=False,
                                            reset_has_spare=False,
                                            reset_count=False,
                                            set_expflag=False)
                except RuntimeError as e:
                    collided.append(assn["robotID"][i])
                    print(f"RuntimeError encountered for robotID {assn['robotID'][i]}: {e}")
                    continue

                dat["robotID"][i] = -1
                dat["holeID"][i] = -1
                dat["assigned"][i] = 0

                dat["robotID"][use] = assn["robotID"][i]
                # print(f"Switching robotID for {oid}: {dat['robotID'][use]}", assn["robotID"][i])
                dat["holeID"][use] = assn["holeID"][i]
                dat["assigned"][use] = 0

            # Overwrite the image data in extension 1
            fits[2].write(dat)
        with fitsio.FITS(outfile, "rw") as fits:
            # in case we run again after assigning real cadence
            fits[0].write_key("NEXP", 1)
            fits[0].write_key("FCADENCE", "bright_1x1")

        f = field.Field(racen=racen, deccen=deccen, pa=pa,
                        observatory=observatory.lower(), observe_epoch=n.strftime("%Y-%m-%d"),)

        f.fromfits(outfile)
        # print("validation errors: ", f.validate())

        collided = []

        for iexp, rg in enumerate(f.robotgrids):
            for robotID in rg.robotDict:
                try:
                    if(rg.isCollided(robotID)):
                        print("collided ", robotID)
                        collided.append(robotID)
                except RuntimeError as e:
                    collided.append(robotID)
        if len(collided) == 0:
            passing = True


def assign_field(racen, deccen, targtab,
                 field_id=999999,
                 cacheDir=None,
                 observatory=None,
                 cadence="bright_1x1",
                 design_mode=None):
    """
    Assigns targets to a field and writes the design to a FITS file.
    
    Parameters
    ----------
    racen : float
        Right ascension of the field center in degrees.
    deccen : float
        Declination of the field center in degrees.
    targtab : numpy structured array
        Array of targets to assign.
    field_id : int, optional
        Identifier for the field. Default is 999999.
    cacheDir : str, optional
        Directory to store the output FITS file. If None, uses the ROBOSTRATEGY_DATA environment variable.
    observatory : str
        Observatory name, 'APO' or 'LCO'.
    cadence : str, optional
        Cadence string for the field. Default is "bright_1x1".
    design_mode : str, optional
        Design mode for the field. If None, uses the default design mode.
    
    Returns
    -------
    fitsoutfname : str
        Path to the output FITS file containing the assigned design.
    """

    if cacheDir is None:
        cacheDir = os.getenv("ROBOSTRATEGY_DATA")
    if not os.path.exists(cacheDir):
        os.makedirs(cacheDir)

    rundir = os.path.dirname(cacheDir)
    cadfiles = glob.glob(os.path.join(rundir, "cadence*fits"))
    if len(cadfiles) > 0:
        print(f"Using cadence file {cadfiles[0]}")
        roboscheduler.cadence.CadenceList().fromfits(cadfiles[0])
    else:
        print("No cadence file found in {rundir}, using default test cadence".format(rundir=rundir))
        test_cads = os.getenv("ROBOSTRATEGY_DATA") + "/test_cadences.fits"
        roboscheduler.cadence.CadenceList().fromfits(test_cads)

    fitsoutfname = os.path.join(cacheDir, f"field_{field_id}.fits")
    
    print(f"Making designs for {field_id} at {racen:.5f} {deccen:+.5f}")
    start = time.time()

    if observatory.upper() == "APO":
        position_angle = 40.
    elif observatory.upper() == "LCO":
        position_angle = 270.

    fiberType = np.zeros(len(targtab), dtype=(np.str_, 6))
    fiberType[np.isin(targtab["lambda_eff"], [0., 5400.])] = "BOSS"
    fiberType[np.isin(targtab["lambda_eff"], [16000.])] = "APOGEE"

    targtab["fiberType"] = fiberType

    print("create field object...")
    n = datetime.now()
    f = field.Field(racen=racen, deccen=deccen, pa=position_angle, fieldid=field_id,
                    field_cadence=cadence, observatory=observatory.lower(),
                    offset_min_skybrightness=0.0, observe_epoch=n.strftime("%Y-%m-%d"),
                    verbose=True, veryverbose=False,
                    #bright_neighbors=False, reset_bright=True,
    )
    if design_mode is not None:
        clist = roboscheduler.cadence.CadenceList()
        cad = clist.cadences[cadence]
        # nepochs = int(cadence.split("_")[-1].split("x")[0])
        f.design_mode = np.array([design_mode for i in range(cad.nepochs)])
    print("design_mode", f.design_mode)

    # assign targets
    print("Assigning targets...")
    start2 = time.time()
    f.targets_fromarray(targtab)
    # f.assign()
    f.assign_science_and_calibs()
    print(f"Took {time.time()-start2:.1f}s")
    print("validation concerns: ", f.validate())
    print(f.assess())
    print(f"Done with RS, writing to {fitsoutfname}")
    f.tofits(filename=fitsoutfname)

    ot = obstime.ObsTime(observatory=observatory.lower(),
                         date=n.strftime("%Y-%m-%d"))
    obsTime = coordio.time.Time(ot.nominal(lst=racen)).jd

    #### Mugatu Validation
    # create a mugatu.FPSDesign object that is specified as a manual design
    fps_design = FPSDesign(design_pk=-1,
                           obsTime=obsTime,
                           design_file=fitsoutfname,
                           manual_design=True,
                           exp=0,
                           offset_min_skybrightness=0.0)
    print("Mugatu validation...")

    validation_path = os.path.join(cacheDir, f"validation_{field_id}.txt")
    try:
        fps_design.validate_design()
    except Exception as e:
        writeValidation(validation_path, f"{field_id}:Validation failed, \n {e}")
        return fitsoutfname
    print(len(fps_design.targets_unassigned),fps_design.targets_unassigned)
    print(len(fps_design.targets_collided),fps_design.targets_collided)

    writeValidation(validation_path, f"{field_id}: Unassigned targets: {len(fps_design.targets_unassigned)}. Collided targets: {len(fps_design.targets_collided)}")

    print(f"Finished designs for {field_id} at {racen:.5f} {deccen:+.5f} in {time.time()-start:.1f}sec ({fitsoutfname})")
    return fitsoutfname


def create_field(racen, deccen,
                 field_id=999999,
                 cacheDir=None,
                 observatory=None,
                 cadence="bright_1x1",
                 design_mode=None,
                 cartons=[],
                 cache=False,
                 clobber=False,
                 toggle_fibers=False,
                 nexp=1,
                 fcadence="bright_1x1"):
    """
    Create a field from scratch given cartons and field center.

    Parameters
    ----------
    racen : float
        Right ascension of the field center in degrees.
    deccen : float
        Declination of the field center in degrees.
    field_id : int, optional
        Identifier for the field. Default is 999999.
    cacheDir : str, optional
        Directory to store the output FITS file. If None, uses the ROBOSTRATEGY_DATA environment variable.
    observatory : str
        Observatory name, 'APO' or 'LCO'.
    cadence : str, optional
        Cadence string for the field. Default is "bright_1x1".
    fcadence : str, optional
        real cadence string for the field. Default is "bright_1x1".
    design_mode : str, optional
        Design mode for the field. If None, uses the default design mode.
    cartons : list of dict, optional
        List of cartons to query. Each carton should be a dictionary with keys 'carton' and 'plan'.
    cache : bool, optional
        Whether to cache the results to disk. Default is False.
    clobber : bool, optional
        Whether to overwrite existing cached target file. Default is False.
    toggle_fibers : bool, optional
        Whether to toggle fibers after assignment. Default is False.
    
    Returns
    -------
    fitsoutfname : str
        Path to the output FITS file containing the assigned design.
    """

    with db.atomic():
        db.execute_sql("SET LOCAL enable_mergejoin = off")

        targtab = query_field(racen, deccen, field_id=field_id, 
                            cartons=cartons, cache=cache, cacheDir=cacheDir, 
                            observatory=observatory, clobber=clobber)

    # priorities, counts = np.unique(targtab['priority'], return_counts=True)
    # for pri, cnt in zip(priorities, counts):
    #     print(f"Priority {pri}: {cnt} targets")

    assign_field(racen, deccen, targtab,
                 field_id=field_id,
                 cacheDir=cacheDir,
                 observatory=observatory,
                 cadence=cadence,
                 design_mode=design_mode)

    if toggle_fibers:
        toggleFibers(cacheDir, field_id)

    with fitsio.FITS(os.path.join(cacheDir, f"field_{field_id}.fits"), "rw") as fits:
        fits[0].write_key("NEXP", nexp)
        fits[0].write_key("FCADENCE", fcadence)


def fields_from_file(input_yaml, clobber=False):
    """
    Create fields from a YAML input file.

    Parameters
    ----------
    input_yaml : str
        Path to the input YAML file containing field definitions.
    clobber : bool, optional
        Whether to overwrite existing cached target files. Default is False.

    Returns
    -------
    None
    """

    with open(input_yaml, 'r') as f:
        field_params = yaml.safe_load(f)

    fields = field_params.get('fields', [])
    cacheDir = field_params.get('cacheDir', None)
    cache = field_params.get('cache', False)
    cartons = field_params.get('cartons', [])
    observatory = field_params.get('observatory', None)

    for field in fields:
        racen = field['racen']
        deccen = field['deccen']
        field_id = field.get('field_id', 999999)
        if len(cartons) == 0:
            cartons = field.get('cartons', [])
        cadence = field.get('cadence', "bright_1x1")
        design_mode = field.get('design_mode', None)
        nexp = field.get('nexp', 1)
        toggle_fibers = field.get('toggle_fibers', False)
        fcadence = field.get('fcadence', "bright_1x1")

        print(f"Creating field {field_id} at RA={racen}, Dec={deccen} from file {input_yaml}")

        create_field(racen, deccen,
                     field_id=field_id,
                     cacheDir=cacheDir,
                     observatory=observatory,
                     cadence=cadence,
                     design_mode=design_mode,
                     cartons=cartons,
                     cache=cache,
                     clobber=clobber,
                     toggle_fibers=toggle_fibers,
                     nexp=nexp,
                     fcadence=fcadence)


def one_field_from_file(input_yaml, clobber=False):
    """
    Create a field from a YAML input file.

    Parameters
    ----------
    input_yaml : str
        Path to the input YAML file containing field definition.
    clobber : bool, optional
        Whether to overwrite existing cached target file. Default is False.

    Returns
    -------
    None
    """

    with open(input_yaml, 'r') as f:
        field = yaml.safe_load(f)

    cacheDir = field.get('cacheDir', None)
    cache = field.get('cache', False)
    cartons = field.get('cartons', [])
    observatory = field.get('observatory', None)

    racen = field['racen']
    deccen = field['deccen']
    field_id = field.get('field_id', 999999)
    cadence = field.get('cadence', "bright_1x1")
    design_mode = field.get('design_mode', None)
    toggle_fibers = field.get('toggle_fibers', False)
    nexp = field.get('nexp', 1)
    fcadence = field.get('fcadence', "bright_1x1")

    print(f"Creating field {field_id} at RA={racen}, Dec={deccen} from file {input_yaml}")

    create_field(racen, deccen,
                 field_id=field_id,
                 cacheDir=cacheDir,
                 observatory=observatory,
                 cadence=cadence,
                 design_mode=design_mode,
                 cartons=cartons,
                 cache=cache,
                 clobber=clobber,
                 toggle_fibers=toggle_fibers,
                 nexp=nexp,
                 fcadence=fcadence)
