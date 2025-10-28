import numpy as np
#this was some sample distributions for generating perp transforms of objects to approximate a distribution of positions in photographs. I mean, it probably helps a little. Maybe. Didn't test it. Sorry.

'''
rolldistribution = [
    [ 0, 16], 
    [ 5, 16],
    [10, 8],
    [15, 8],
    [20, 8],
    [25, 4],
    [30, 4],
    [35, 4],
    [40, 4],
    [45, 2],
    [50, 2],
    [55, 1]
    ]
'''
#2018-05-02-0721-41 I want more high negative rolls
rolldistribution = [
    [ 0, 20], 
    [ 5, 20],
    [10, 16],
    [15, 16],
    [20, 16],
    [25, 16],
    [30, 8],
    [35, 8],
    [40, 8],
    [45, 4],
    [50, 4],
    [55, 2]
    ]
pitchdistribution = [
    [ 0, 100], 
    [ 5, 64],
    [10, 32],
    [15, 16],
    [20, 8],
    [25, 8],
    [30, 4],
    [35, 4],
    [40, 4],
    [45, 2],
    [50, 2],
    [55, 2]
    ]
'''
yawdistribution = [
    [ 0, 128], 
    [ 5, 32],
    [10, 6],
    [15, 6],
    [20, 4],
    [25, 2],
    [30, 2],
    [35, 2],
    [40, 2]
    ]
'''
yawdistribution = [
    [ 0, 96], 
    [ 5, 32],
    [10, 8],
    [15, 8],
    [20, 8],
    [25, 4],
    [30, 4],
    [35, 4],
    [40, 8]
    ]
ndistdistribution = np.array([
    [ 500, 200, 0.2 ],
    [ 1000, 300, 0.6 ],
    [ 2400, 1200, 0.2 ]
    ])
#just making up numbers. There's also the incidence of flips, 90-180-270 degree rotates, and so on.
#np.set_printoptions(suppress=True) #this suppresses the scientific notation
def distributize(mylist):
    myarray = np.array(mylist)
    return np.column_stack((myarray[:,0], myarray[:,1] / sum(myarray[:,1])))
def randomRPYD():
    #roll is mostly negative. Let's say 90% chance of negative.
    #yaw precision is 0.1, others can use 0.5.
        #let's just use a continuous distribution there.
    #let's just say pitch is equally likely to be positive or negative.
    #yaw can be modified by having 90, 180, or 270 degrees added to it
        #+90: (-45, 45) -> (45, 135)
        #+180: (-45, 45) -> (135, 225)
        #+270: (-45, 45) -> (225, 315)
        #let's just say -45, 45 happens 80% of the time, +90 happens 5%, +180 happens 5%, +270 happens 5%.
    #how is ndist distributed? Let's say 20% of images are in [250,750], 60% are in [700,1300], and 20% are in [1200,3600]. Distance will have a precision of 50 here.
        #how do I choose from a normal distribution given mean and std?
        #np.random.normal(mean, std, output_shape = none)
    p_rolls, p_pitches, p_yaws = distributize(rolldistribution), distributize(pitchdistribution), distributize(yawdistribution)
    roll = np.random.choice(p_rolls[:,0], p=p_rolls[:,1])
    roll += np.random.rand()*5
    roll = (20*roll).round(-1)/20
    roll *= np.random.choice([-1, 1], p=[0.9,0.1])
    pitch = np.random.choice(p_pitches[:,0], p=p_pitches[:,1])
    pitch += np.random.rand()*5
    pitch *= np.random.choice([-1, 1], p=[0.5,0.5])
    pitch = (20*pitch).round(-1)/20
    yaw = np.random.choice(p_yaws[:,0], p=p_yaws[:,1])
    yaw += np.random.rand()*5
    yaw = yaw.round(1)
    #2018-05-09-0739-24 high rotations are more likely to be flipped/rotated, too
    if yaw <= 30:
        yaw += np.random.choice([0, 90, 180, 270], p=[0.8, 0.05, 0.1, 0.05])
    else:
        yaw += np.random.choice([0, 90, 180, 270], p=[0.5, 0.15, 0.2, 0.15])
    #2018-05-09-0743-09 Also, right rotations are predominant. This may explain my training errors.
    yaw *= np.random.choice([-1, 1], p=[0.5,0.5])
    ndist_index = np.random.choice(np.arange(len(ndistdistribution)), p=ndistdistribution[:,2])
    ndist_distdata = ndistdistribution[ndist_index][0:2]
    ndist = np.round(np.random.normal(ndist_distdata[0], ndist_distdata[1])/50)*50
    ndist = min(3600, max(200, ndist))
    return roll, pitch, yaw, ndist
