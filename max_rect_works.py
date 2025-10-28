import numpy as np
import time
import math
'''
based on and modified from https://github.com/planetlabs/maxrect/blob/master/maxrect/__init__.py
    I added a missing wraparound edge constraint (last vertex to first vertex)
    I also changed the solver from cvxpy.CVXOPT to cvxpy.ECOS, because CVXOPT was getting errors on some cases and ECOS wasn't.
    Basically, it couldn't inscribe in a parallelogram without fixing this.
This kind of solver takes O(n) time. I read about an O(log n) time solution, but couldn't fully implement the algorithm.
    http://www.cs.unc.edu/~snoeyink/papers/ins-rect.ps.gz
    https://www.researchgate.net/publication/2522287_Computing_the_Largest_Inscribed_Isothetic_Rectangle?_sg=1IAJ43NpX4Vj77XS6k_eUuPUmmzYnQMqJM_ZKVGZLp7nF3DBs7zAZ0CyYV9SQ8qaLY-Axwm4gIo2Ld8
'''

#How to describe a polygon rectangle as equations?
#get four lines
#it's between the four lines.
#maximize area.

import cvxpy

def my_maxrect(coordinates, mysolver = cvxpy.ECOS):
    """
    Find the largest, inscribed, axis-aligned rectangle.
    :param coordinates:
        A list of of [x, y] pairs describing a closed, convex polygon.
    """
    coordinates = orderPoints(coordinates)
    coordinates = np.array(coordinates)
    x_range = np.max(coordinates, axis=0)[0]-np.min(coordinates, axis=0)[0]
    y_range = np.max(coordinates, axis=0)[1]-np.min(coordinates, axis=0)[1]
    scale = np.array([x_range, y_range])
    sc_coordinates = coordinates/scale
    inside_pt = getCentroid(sc_coordinates)
    #
    A1, A2, B = pts_to_leq(sc_coordinates)
    #
    bl = cvxpy.Variable(2)
    tr = cvxpy.Variable(2)
    br = cvxpy.Variable(2)
    tl = cvxpy.Variable(2)
    obj = cvxpy.Maximize(cvxpy.log(tr[0] - bl[0]) + cvxpy.log(tr[1] - bl[1]))
    constraints = [bl[0] == tl[0],
                   br[0] == tr[0],
                   tl[1] == tr[1],
                   bl[1] == br[1],
                   ]
    for i in range(len(B)):
        if inside_pt[0] * A1[i] + inside_pt[1] * A2[i] <= B[i]:
            constraints.append(bl[0] * A1[i] + bl[1] * A2[i] <= B[i])
            constraints.append(tr[0] * A1[i] + tr[1] * A2[i] <= B[i])
            constraints.append(br[0] * A1[i] + br[1] * A2[i] <= B[i])
            constraints.append(tl[0] * A1[i] + tl[1] * A2[i] <= B[i])
        else:
            constraints.append(bl[0] * A1[i] + bl[1] * A2[i] >= B[i])
            constraints.append(tr[0] * A1[i] + tr[1] * A2[i] >= B[i])
            constraints.append(br[0] * A1[i] + br[1] * A2[i] >= B[i])
            constraints.append(tl[0] * A1[i] + tl[1] * A2[i] >= B[i])
    prob = cvxpy.Problem(obj, constraints)
    #prob.solve(solver=cvxpy.CVXOPT, verbose=True, max_iters=1000, reltol=1e-9)
    #prob.solve(solver=cvxpy.ECOS, verbose=True, max_iters=1000, reltol=1e-9)
    prob.solve(solver=mysolver, verbose=False, max_iters=1000, reltol=1e-9)
    bottom_left = np.array(bl.value).T * scale
    top_right = np.array(tr.value).T * scale
    return makeRectangleFromLLUR(list(bottom_left[0]), list(top_right[0]))
def makeRectangleFromLLUR(ll, ur):
    tl = [ll[0], ur[1]]
    tr = ur
    bl = ll
    br = [ur[0], ll[1]]
    return np.array([tl, tr, br, bl])
def orderPoints(pointslist, counterclockwise = True):
    centroid = getCentroid(pointslist)
    if counterclockwise:
        sign = 1
    else:
        sign = -1
    angles = sign * np.array([getAngleBetweenTwoPoints(centroid, x) for x in pointslist])
    orderedpoints = pointslist[np.argsort(angles)]
    return orderedpoints
def getCentroid(pointslist):
    centroid = np.array([sum(pointslist[:,0])/len(pointslist[:,0]), sum(pointslist[:,1])/len(pointslist[:,1])])
    return centroid
def getAngleBetweenTwoPoints(pointA_centroid, pointB):
    return (180/math.pi*np.arctan2(pointB[1] - pointA_centroid[1], pointB[0] - pointA_centroid[0])) % 360
def pts_to_leq(coords):
    """
    Converts a set of points to form Ax = b, but since
    x is of length 2 this is like A1(x1) + A2(x2) = B.
    returns A1, A2, B
    """
    A1 = []
    A2 = []
    B = []
    #for i in range(len(coords) - 1):
    for i in range(len(coords)):
        pt1 = coords[i]
        #pt2 = coords[i + 1]
        pt2 = coords[(i + 1) % len(coords)]
        a1, a2, b = two_pts_to_line(pt1, pt2)
        A1.append(a1)
        A2.append(a2)
        B.append(b)
    return A1, A2, B
def two_pts_to_line(pt1, pt2):
    """
    Create a line from two points in form of
    a1(x) + a2(y) = b
    """
    pt1 = [float(p) for p in pt1]
    pt2 = [float(p) for p in pt2]
    try:
        slp = (pt2[1] - pt1[1]) / (pt2[0] - pt1[0])
    except ZeroDivisionError:
        slp = 1e5 * (pt2[1] - pt1[1])
    a1 = -slp
    a2 = 1.
    b = -slp * pt1[0] + pt1[1]
    return a1, a2, b

#tests for stuff, when it was breaking.
def timetests_maxrect(mysolver = cvxpy.ECOS):
    quad_corners = np.array([[-341.5,   91.5], [ -91.5, -341.5], [ 341.5,  -91.5], [  91.5,  341.5]])
    quad_corners += 341.5
    print(quad_corners)
    time_start = time.time()
    max_rect = my_maxrect(quad_corners, mysolver)
    time_end = time.time()
    print(max_rect)
    print(round(time_end - time_start, 2), "seconds to do the thing 1.")
        #0.98
        #0.05
    
    quad_corners = np.array([[62,78], [107,29], [317,103], [142,182]])
    print(quad_corners)
    time_start = time.time()
    max_rect = my_maxrect(quad_corners, mysolver)
    time_end = time.time()
    print(max_rect)
    print(round(time_end - time_start, 2), "seconds to do the thing 2.")
        #0.82
        #0.03
    
    quad_corners = np.array([[0,0], [500,0], [500,500], [0,500]]) #square
    print(quad_corners)
    time_start = time.time()
    max_rect = my_maxrect(quad_corners, mysolver)
    time_end = time.time()
    print(max_rect)
    print(round(time_end - time_start, 2), "seconds to do the thing 3.")
        #0.06
        #stalls
    
    quad_corners = np.array([[36,118], [110,70], [626,70], [367,276]]) #horizontal edge
    print(quad_corners)
    time_start = time.time()
    max_rect = my_maxrect(quad_corners, mysolver)
    time_end = time.time()
    print(max_rect)
    print(round(time_end - time_start, 2), "seconds to do the thing 4.")
    
        #3.2
        #stalls
    
    quad_corners = np.array([[455, 136], [513, 376], [231, 287], [289, 527]])
    print(quad_corners)
    time_start = time.time()
    max_rect = my_maxrect(quad_corners, mysolver)
    time_end = time.time()
    print(max_rect)
    print(round(time_end - time_start, 2), "seconds to do the thing 5.")
        #0.92
        #complains about a self-intersection
    
    quad_corners = np.array([[62,78], [107,29], [317,103], [142,182]])
    print(quad_corners)
    time_start = time.time()
    max_rect = my_maxrect(quad_corners, mysolver)
    time_end = time.time()
    print(max_rect)
    print(round(time_end - time_start, 2), "seconds to do the thing 6.")
        #0.84
        #0.03
    
    quad_corners = np.array([[0,0], [75,75], [225,125], [150,50]]) #parallelogram
    print(quad_corners)
    time_start = time.time()
    max_rect = my_maxrect(quad_corners, mysolver)
    time_end = time.time()
    print(max_rect)
    print(round(time_end - time_start, 2), "seconds to do the thing 7.")
        #0.06 and fails
        #Solver CVXOPT failed. Try another solver.
    
    quad_corners = np.array([[0,0], [75,75], [225,125], [150,60]]) #almost-parallelogram
    print(quad_corners)
    time_start = time.time()
    max_rect = my_maxrect(quad_corners, mysolver)
    time_end = time.time()
    print(max_rect)
    print(round(time_end - time_start, 2), "seconds to do the thing 8.")
        #0.06 and fails
        #0.03
    return