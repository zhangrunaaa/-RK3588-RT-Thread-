import sys, os
d = r"D:\embedded\机械臂\example\ST\project"

# First, revert SERVO_ZERO in arm_kinematics.py to original values
kpath = os.path.join(d, "arm_kinematics.py")
with open(kpath, "r", encoding="utf-8") as f:
    k = f.read()
k = k.replace("SERVO_ZERO = {1: 3067, 2: 1007, 3: 2050, 4: 2047, 5: 4049, 6: 1447}",
              "SERVO_ZERO = {1: 145, 2: 128, 3: 933, 4: 3253, 5: 46, 6: 1750}")
with open(kpath, "w", encoding="utf-8") as f:
    f.write(k)

# Then update arm_ik_control.py
fpath = os.path.join(d, "arm_ik_control.py")
with open(fpath, "r", encoding="utf-8") as f:
    c = f.read()

# Revert CAL_ZERO
c = c.replace("CAL_ZERO = {1: 3067, 2: 1007, 3: 2050, 4: 2047, 5: 4049, 6: 1447}",
              "CAL_ZERO = {1: 145, 2: 128, 3: 933, 4: 3253, 5: 46, 6: 1750}")

# Keep DISPLAY OFFSET (so ID2 shows 0 at straight up, ID3/ID4 look right)
# But update offset for all joints to match original zeros at straight-up
# At straight-up with original zeros: ID1=257, ID2=167, ID3=-98, ID4=-106
# We want display to show 0, so offsets = -raw value
c = c.replace("CAL_DISP_OFFSET = {1: 0, 2: -90, 3: 0, 4: 0, 5: 0, 6: 0}",
              "CAL_DISP_OFFSET = {1: 0, 2: -167, 3: -98, 4: -106, 5: 0, 6: 0}")

# Update auto_home to use ORIGINAL zeros for straight-up
# With original zeros, the home servo positions at straight-up need to be computed
# ID2 at display=0 means raw=167, servo = 128 + 167/0.08789 = 128 + 1900 = 2028 (close to 2031)
# Actually let me just use the RAW servo values the user measured
c = c.replace("home_servos = {1: 3067, 2: 2031, 3: 2050, 4: 2047, 5: 4049, 6: 1447}",
              "home_servos = {1: 145, 2: 2031, 3: 933, 4: 3253, 5: 46, 6: 1750}")

with open(fpath, "w", encoding="utf-8") as f:
    f.write(c)

import py_compile
py_compile.compile(fpath, doraise=True)
py_compile.compile(kpath, doraise=True)
print("Reverted zeros to original")

# Verify
sys.path.insert(0, d)
from arm_kinematics import *
print()
print("Original zeros restored:", SERVO_ZERO)
print()
# Check straight-up with display
sv = {1:145, 2:2031, 3:933, 4:3253}
print("At straight-up (original zeros):")
for sid in [1,2,3,4]:
    a = servo_to_angle(sid, sv[sid])
    da = display_angle(sid, a)
    print("  ID%d: raw=%.1f display=%.1f" % (sid, a, da))

print()
for t in [(0,0,30), (0,0,20), (8,0,20)]:
    r = ik_search(*t)
    if r:
        print("IK %s OK err=%.2f" % (str(t), r["error_cm"]))
    else:
        print("IK %s UNREACHABLE" % str(t))
