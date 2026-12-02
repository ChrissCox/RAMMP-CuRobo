# One box of a client's own obstacles (UpdateScene), in the request's frame.
# The shape of rammp_arm_interfaces/CollisionBox; a type of its own because
# this package depends on no RAMMP package.
string name                 # unique among its owner's boxes
geometry_msgs/Pose pose     # the box's centre and orientation
# Full extents along the box's own x, y, z (m), each > 0: the object's own
# size. The planner pads every side by its own collision margin, as it pads
# every obstacle, so do not add a margin of your own.
geometry_msgs/Vector3 dims
