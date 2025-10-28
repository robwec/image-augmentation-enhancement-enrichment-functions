import numpy as np
import math

#manually doing math for roll-pitch-yaw transformation (really also includes XYZ, too. Called "six degrees of freedom". In this case I just handle the Z or viewer distance, because my objects were always centered). I had a bunch of other test functions for doing the math backwards, too, solve/estimate for roll-pitch-yaw-distance given landmark coordinates.

def getNewPointsList_forPointsList(mypointslist, roll, pitch, yaw, neutraldistance=10000):
    mymatrix = rotMatrix(roll, pitch, yaw)
    mypointslist_centered = center_points(mypointslist)
    newpointslist = np.array(list(map(lambda x: np.array(np.matmul(np.array([x[0], x[1], 0]), mymatrix))[0], mypointslist_centered)))
    #now transform these into 2D.
    new2dpointslist = project3D_to2D(newpointslist, neutraldistance)
    new2dpointslist = np.round(new2dpointslist).astype(int)
    return new2dpointslist
#"roll, pitch, yaw" actually gets multiplied in order "yaw, pitch, roll"
def rotMatrix(psi_degrees, theta_degrees, phi_degrees):
    zx = np.matmul(yawMatrix(phi_degrees), pitchMatrix(theta_degrees))
    zxy = np.matmul(zx, rollMatrix(psi_degrees))
    return zxy
def pitchMatrix(theta_degrees):
    theta_rads = math.radians(theta_degrees)
    return np.matrix([
        [math.cos(theta_rads), 0, -math.sin(theta_rads)],
        [0, 1, 0],
        [math.sin(theta_rads), 0, math.cos(theta_rads)]
        ])
def rollMatrix(psi_degrees):
    psi_rads = math.radians(psi_degrees)
    return np.matrix([
        [1, 0, 0],
        [0, math.cos(psi_rads), math.sin(psi_rads)],
        [0, -math.sin(psi_rads), math.cos(psi_rads)]
        ])
def yawMatrix(phi_degrees):
    phi_rads = math.radians(phi_degrees)
    return np.matrix([
        [math.cos(phi_rads), math.sin(phi_rads), 0],
        [-math.sin(phi_rads), math.cos(phi_rads), 0],
        [0, 0, 1]
        ])
#
def center_points(mypointslist):
    width = max(list(map(lambda x: x[0], mypointslist))) - min(list(map(lambda x: x[0], mypointslist)))
    height = max(list(map(lambda x: x[1], mypointslist))) - min(list(map(lambda x: x[1], mypointslist)))
    return np.array(list(map(lambda x: np.array([x[0] - width/2, x[1] - height/2]), mypointslist)))
#
def project3D_to2D(mycoordslist, neutraldistance = 10000):
    #neutraldistance = 10000 #just guessing. This represents how far the object is from the viewer. I was only using head-on images where the object was in the center, but if the object could be anywhere then X and Y would also be values, and that would be the full six degrees of freedom along with the roll/pitch/yaw.
    minZ = min(list(map(lambda x: x[2], mycoordslist)))
    negmin = 1
    if minZ > 0:
        negmin = -1
    mycoordslist_movedMinZ_to0 = np.array(list(map(lambda x: [x[0], x[1], x[2] + negmin*math.fabs(minZ)], mycoordslist)))
    mycoordslist_2D_Zscaled = np.array(list(map(lambda x: x*neutraldistance/(neutraldistance+x[2]), mycoordslist_movedMinZ_to0)))
        #this messes up the z coordinates, but whatever. we're just removing them.
    mycoordslist_2D = decenter_points(mycoordslist_2D_Zscaled)
    #no scale factor here. Could get max of width or height, and scale the image so the largest dimension is 500. But I won't.
    return mycoordslist_2D
def decenter_points(mypointslist):
    min_width = min(list(map(lambda x: x[0], mypointslist)))
    wsign = 1 + -2 * (min_width > 0)
    min_height = min(list(map(lambda x: x[1], mypointslist)))
    hsign = 1 + -2 * (min_height > 0)
    return np.array(list(map(lambda x: np.array([x[0] + math.fabs(min_width)*wsign, x[1] + math.fabs(min_height)*hsign]), mypointslist)))