sensor
- ✅ calculating obstacle distance
- ✅ blind spot: cannot detect obstacles if on lane 2


reward system
- ✅ +1.0 when car moves forward ( when x_pos increases )
- ✅ +0.5 when _get_detected_obstacle_dist() == -1.0
    - Creating the Goodhart trap: In lanes 0 and 1, -1.0 usually aligns with an open lane ahead. In lane 2, the blind spot forces _get_detected_obstacle_dist() to return -1.0 even when obstacles exist there.

smoke tests
- ✅ try with an action
- run two contrasting policies