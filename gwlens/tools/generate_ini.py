def write_parameters_ini(output_file="parameters.ini"):
    content = """


    
#****************************************#
[lensing]
#****************************************#

lens_model = point
lens_mass = 1000              
distance_to_lens = 1.0   
distance_to_source = 2.0
velocity = 200
y0 = 0.1                  
time_of_closest_approach = 30   # days from the start of the run (default: the middle)
time_origin = none              # none (default) or first_image
track_tolerance = 1e-6          # accuracy of F along the track
geometric_optics = auto         # none (default) / auto / fixed / only
geometric_tolerance = 1e-3      # accepted |F_wave - F_GO| / sum sqrt|mu| (auto; fixed warns above it)
w_switch = 500                  # fixed: GO if w >= w_switch; auto: no GO below it (optional)
geometric_probes = 32           # auto: initial wave-optics probes along the track

#If you use external-shear

kappa = 0.6
gamma1 = 0.6
gamma2 = 0.0
track_angle = np.pi/6       # direction of motion in the lens plane [rad]


# --- your own model ----------------------------------------------------------------------------------
# lens_function = my_lenses.binary_point     # module.function, importable (on PYTHONPATH)
# lens_model = binary_point                  # the name it is registered under (optional)
# d = 1.0                                    # its parameters


#*****************************************#
[tdfstat]
#*****************************************#
starting_gpstime=1368975618
nseg=2
nod=6
bandwidth=0.5
ov=5.0
detectors=H1,L1,V1
psd-dict={H1:psd/psd_aLIGO_O4high.txt , L1:psd/psd_aLIGO_O4high.txt , V1:psd/psd_aVirgo_O4high.txt }
band=1234
output_dir=cwlens
sun-ephem=sun00-40-DE405.dat
earth-ephem=earth00-40-DE405.dat
grid-file = grid.bin
write_signal= True
lensing=True


#*****************************************#
[cwsignal]
#*****************************************#

frequency = 26.4
spin_down = 0.0
h0 = 1e-26
ra = 3.86687548714555
dec = 0.74835013347064
wobble_angle=1.5707963267948966
inclination=2.984905359501588
polarization=0.61465097870534
reference_phase=0.11626181938654

#*****************************************#
[Inference] 
#*****************************************#
lens-model = point                       # point, sis, cis, nfw, binary_point, point_shear, or mymodule.my_lens
lens-solver = 1d                       # auto | 1d | 2d (Using auto will run 2d, more expensive )
lensed-injection = True                  # inject with the lensed waveform
lensed-recovery = True                   # recover with the lensed waveform
use-lookup-table = False                 # True: interpolate lens-lookup-table (generated from the prior if missing)

# lens-lookup-table = /path/to/table.hdf5
# lensed-lookup-generation = True
# lens-lookup-npool = 4
# lens-lookup-kwargs = {dw: 0.05, dy: 0.002}



recovery_lensmodel = point
recovery_lens_table = #path/to/lens/table.hdf5
injection_lensmodel = point
injection_lens_table = #path/to/lens/table.hdf5




"""
    with open(output_file, "w") as f:
        f.write(content)
    print(f"INI file written to: {output_file}")

def main():
    #Argument parser for CLI. Writes ini in the custom file name.
    import argparse
    parser = argparse.ArgumentParser(description="Generate default parameters.ini")

    parser.add_argument("--output", default="parameters.ini", help="Output INI file name")

    args = parser.parse_args()
    write_parameters_ini(output_file=args.output)
