import numpy as np
import cv2
import os
from subprocess import call
import math
import time
import trans as trans
#import get_isothetic_rect
from subprocess import call
import subprocess
from timeit import timeit

import scipy.stats
from psf2otf import otf2psf, psf2otf
from max_rect_works import my_maxrect, orderPoints

import ctypes
from ctypes import WinDLL
from ctypes import POINTER, c_double
dither_lib = WinDLL("./dither stuff/cpp_dither.dll")

''' how to see stuff:
myimage, grayim = loadim("test.png")
sshow(myimage)
sshow(ctypes_ditherVarcoBreak(grayscaleit(myimage), dither_lib))
'''

def centerCrop(myimage, zoom_rat):
    H, W, *_ = myimage.shape
    if zoom_rat < 0 or zoom_rat < 1:
        print("that's a weird zoom ratio. use between 0 and 1")
        return
    outsize = int(np.round(H/zoom_rat))
    totcrop = H - outsize
    crop_left = (H-outsize)//2
    crop_right = totcrop - crop_left
    myimage = myimage[crop_left:H - crop_right, crop_left:W - crop_right]
    #myimage = stretchImage_toSize(myimage, (H, W))
    return myimage

def isGray(myimage):
    return len(myimage.shape) < 3 or myimage.shape[2] < 3

##############
##preprocess
#you're supposed to do this for the entire dataset?
def datacenter_image(myimage):
    return (myimage - np.mean(myimage))/np.std(myimage)
def grayscaleit(myimage):
    if isGray(myimage):
        return myimage
    else:
        return cv2.cvtColor(myimage, cv2.COLOR_RGB2GRAY)

#############
##dither stuff
def ctypes_ditherVarcoBreak(myimage_orig, mylib):
    myimage = myimage_orig.copy()
    imageisgray = (len(myimage.shape) == 2)
    if imageisgray:
        myimage = myimage.reshape((myimage.shape[0], myimage.shape[1], 1))
    for c in range(myimage.shape[2]):
        thischannel = myimage[:,:,c].copy()
        myimage_pointers = [np.ctypeslib.as_ctypes(x) for x in thischannel]
        myimage_pointers = (POINTER(c_double) * thischannel.shape[0])(*myimage_pointers)
        mylib.dither_VarcoBreak(myimage_pointers, ctypes.c_int(thischannel.shape[0]), ctypes.c_int(thischannel.shape[1]), ctypes.c_double(2))
        myimage[:,:,c] = thischannel
    if imageisgray:
        myimage = myimage[:,:,0]
    return myimage
def ctypes_ditherVarcoBlue(myimage_orig, mylib):
    myimage = myimage_orig.copy()
    imageisgray = (len(myimage.shape) == 2)
    if imageisgray:
        myimage = myimage.reshape((myimage.shape[0], myimage.shape[1], 1))
    for c in range(myimage.shape[2]):
        thischannel = myimage[:,:,c].copy()
        myimage_pointers = [np.ctypeslib.as_ctypes(x) for x in thischannel]
        myimage_pointers = (POINTER(c_double) * thischannel.shape[0])(*myimage_pointers)
        mylib.dither_VarcoBlue(myimage_pointers, ctypes.c_int(thischannel.shape[0]), ctypes.c_int(thischannel.shape[1]), ctypes.c_double(2), ctypes.c_bool(False))
        myimage[:,:,c] = thischannel
    if imageisgray:
        myimage = myimage[:,:,0]
    return myimage

#############
##backgrounds
##
#after you perp/rotate, apply random background selected from image backgrounds pattern, or else use random color or gradient combo.
#sometimes pad the image to a larger size just to apply background? or should it always be cropped. I think it should usually be cropped... at least for the classifier...
#[][][]
#Shadows?

'''
angle_counterclockwise = 30
trans_fun = lambda x: rotate_nocrop(x, 30)
imwithalpha = cv2.cvtColor(myimage, cv2.COLOR_RGB2RGBA)
trans_imwithalpha = trans_fun(imwithalpha)
backgroundimage = cv2.imread("backgrounds/bg_0004.jpg")
background_repeated = repeatBackground(backgroundimage, trans_imwithalpha.shape[0:2])
background_repeated = cv2.cvtColor(background_repeated, cv2.COLOR_RGB2RGBA)
overlay_mine = overlay_images(trans_imwithalpha, background_repeated)
'''
def fillBackground_alreadyTransAlphaed(myimage, backgroundimage):
    myimage_in = recon(myimage)
    backgroundimage = backgroundimage.astype(np.uint8)
    background_repeated = repeatBackground(backgroundimage, myimage_in.shape[0:2])
        #repeat, or stretch? let's just repeat...
    background_repeated = cv2.cvtColor(background_repeated, cv2.COLOR_RGB2RGBA)
    outimage = overlay_images(myimage_in, background_repeated)
    outimage = fastfloat(outimage)
    return outimage
def transform_fillBackground(myimage, trans_fun, backgroundimage):
    imwithalpha = cv2.cvtColor(myimage, cv2.COLOR_RGB2RGBA)
    trans_imwithalpha = trans_fun(imwithalpha)
    background_repeated = repeatBackground(backgroundimage, trans_imwithalpha.shape[0:2])
        #repeat, or stretch? let's just repeat...
    background_repeated = cv2.cvtColor(background_repeated, cv2.COLOR_RGB2RGBA)
    outimage = overlay_images(trans_imwithalpha, background_repeated)
    return outimage
#>>> backgroundimage = cv2.imread("backgrounds/bg_0004.jpg")
def repeatBackground(backgroundimage, imshape_2d):
    scaleshape = (min(backgroundimage.shape[0], imshape_2d[0]), min(backgroundimage.shape[1], imshape_2d[1]))
    if scaleshape != backgroundimage.shape[0:2]:
        backgroundimage = stretchImage_toSize(backgroundimage, imshape_2d)
    bg_shape = backgroundimage.shape[0:2]
    tilenums = np.array([np.ceil(imshape_2d[0]/bg_shape[0]), np.ceil(imshape_2d[1]/bg_shape[1]), 1]).astype(int)
    backgroundimage = np.tile(backgroundimage, tilenums)[:imshape_2d[0], :imshape_2d[1]]
    return backgroundimage
def overlay_images(foreground, background, preserve_alpha = False):
    alpha_1 = foreground[:,:,3:]
    if preserve_alpha:
        alpha_2 = background[:,:,3:]
        alpha_2 = fastfloat(alpha_2) * fastfloat(255 - alpha_1)
        alpha_2 = recon(alpha_2)
        alpha_out = alpha_1 + alpha_2
        alpha_1_rep = cv2.cvtColor(alpha_1, cv2.COLOR_GRAY2BGR)
        alpha_2_rep = cv2.cvtColor(alpha_2, cv2.COLOR_GRAY2BGR)
        color_out = np.uint8(cv2.addWeighted(fastfloat(foreground[:,:,:-1])*fastfloat(alpha_1_rep), 255.0, fastfloat(background[:,:,:-1]) * fastfloat(alpha_2_rep), 255.0, 0.0))
        outimage = np.concatenate((color_out, alpha_out), axis=2)
    else:
        alpha_2 = 255 - alpha_1
        alpha_1_rep = cv2.cvtColor(alpha_1, cv2.COLOR_GRAY2BGR)
        alpha_2_rep = cv2.cvtColor(alpha_2, cv2.COLOR_GRAY2BGR)
        outimage = np.uint8(cv2.addWeighted(fastfloat(foreground[:,:,:3]) * fastfloat(alpha_1_rep), 255.0, fastfloat(background[:,:,:3]) * fastfloat(alpha_2_rep), 255.0, 0.0))
    return outimage
def padImage_toSize(myimage, size_h, size_w, backgroundimage = None, padcolor = [1.0,1.0,1.0]):
    H, W = myimage.shape[0:2]
    if size_h < H or size_w < W:
        print("padImage error: the padded output shape can't be smaller than the input image shape.")
    top = (size_h - H)//2
    bottom = size_h - H - top
    left = (size_w - W)//2
    right = size_w - W - left
    if type(backgroundimage) == type(None):
        myimage = cv2.copyMakeBorder(myimage, top, bottom, left, right, cv2.BORDER_CONSTANT, value=padcolor)
    else:
        backgroundimage = repeatBackground(backgroundimage, (size_h, size_w))
        backgroundimage[top:noneIfZero(-bottom), left:noneIfZero(-right)] = myimage
        myimage = backgroundimage
    return myimage
def noneIfZero(anindexthatshouldnotbezero):
    if anindexthatshouldnotbezero == 0:
        return None
    return anindexthatshouldnotbezero

#let's make an image generator!
#obvious: rotate, flip, zoom (by how much?), scale/stretch, translate
    #zoom is basically just crop.
#not so obvious: brightness/contrast, salt/pepper noise, blur, add to hue/saturation, lens flare
#hard: background augmentation, GAN

##########
##Image loading and displaying stuff
##
def showImage(myimage, mypath = "zzztestcoords.jpg", show = True):
    if mypath == None:
        mypath = "zzztestcoords.jpg"
    cv2.imwrite(mypath, myimage)
    if show:
        call(mypath, shell=True)
    return
def sshow(image, name = None, showit = True):
    if type(name) == type(None):
        showImage(recon(image), mypath = None, show = showit)
    else:
        showImage(recon(image), name, showit)
    return
def transparentToWhite(myimage, alpha_thresh=200):
    alpha_channel = myimage[:,:,3]
    mask = (alpha_channel > alpha_thresh).astype("uint8")
    color = myimage[:,:,0:3]
    allwhite = np.tile(255, (myimage.shape[0], myimage.shape[1], 3)).astype("uint8")
    new_img = cv2.bitwise_not(cv2.bitwise_not(color), allwhite, mask)
    return new_img
    #[][][]2018-05-07-1119-05 I notice I could also do a content-aware fill instead of this. If I knew how to do that...
def recon(myimage_float): #reconstitutes float images to uint8
    dst = np.empty(myimage_float.shape)
    #return np.round(cv2.normalize(myimage_float, dst = dst, alpha = 0, beta = 255, norm_type = cv2.NORM_MINMAX)).astype(np.uint8)
        #slow?
    return cv2.normalize(myimage_float, dst = dst, alpha = 0, beta = 255, norm_type = cv2.NORM_MINMAX).astype(np.uint8)
def cvnormit(myimage_float):
    dst = np.empty(myimage_float.shape)
    #return np.clip(cv2.normalize(myimage_float, dst = dst, alpha = 0.0, beta = 1.0, norm_type = cv2.NORM_MINMAX), 0., 1.0)
    return cv2.normalize(myimage_float, dst = dst, alpha = 0.0, beta = 1.0, norm_type = cv2.NORM_MINMAX)
def fastfloat(myuint8image):
    return myuint8image * (1/255.)
def loadim(imagename = "test.png"):
    myimage = cv2.imread(imagename, cv2.IMREAD_UNCHANGED)
    y = myimage.copy()
    if len(y.shape) == 3 and myimage.shape[2] == 4: #it has alpha
        y = transparentToWhite(y, alpha_thresh = 200)
    if len(y.shape) == 3:
        yg = cv2.cvtColor(y, cv2.COLOR_RGB2GRAY)
    else:
        yg = y.copy()
    #yg = (yg.astype(float)/255.)
    yg = fastfloat(yg)
    if len(yg.shape) < 3:
        yg = yg.reshape(y.shape[0], y.shape[1], 1)
    #y = (y.astype(float)/255.)
    y = fastfloat(y)
    if len(y.shape) < 3:
        y = y.reshape(y.shape[0], y.shape[1], 1)
    return y, yg

#############
##rotation functions
##
def rotate_nocrop(myimage, angle_counterclockwise):
    # CREDIT: https://www.pyimagesearch.com/2017/01/02/rotate-images-correctly-with-opencv-and-python/
    (h, w) = myimage.shape[:2]
    (cX, cY) = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D((cX, cY), angle_counterclockwise, 1.0)
    cos = np.abs(M[0, 0])
    sin = np.abs(M[0, 1])
    nW = int(np.round((h * sin) + (w * cos)))
    nH = int(np.round((h * cos) + (w * sin)))
    M[0, 2] += (nW / 2) - cX
    M[1, 2] += (nH / 2) - cY
    return cv2.warpAffine(myimage, M, (nW, nH), borderMode = cv2.BORDER_REPLICATE, borderValue = 1.)

def rotate_cropToMaxArea_rotatedRect(myimage, angle_counterclockwise):
    wr, hr = rotatedRectWithMaxArea(myimage.shape[1], myimage.shape[0], math.radians(angle_counterclockwise))
    rotated = rotate_nocrop(myimage, angle_counterclockwise)
    h, w = rotated.shape[0:2]
    y1 = h//2 - int(np.round(hr/2))
    y2 = y1 + int(np.round(hr))
    x1 = w//2 - int(np.round(wr/2))
    x2 = x1 + int(np.round(wr))
    return rotated[y1:y2, x1:x2]
def rotatedRectWithMaxArea(w, h, angle):
    """
    Given a rectangle of size wxh that has been rotated by 'angle' (in
    radians), computes the width and height of the largest possible
    axis-aligned rectangle (maximal area) within the rotated rectangle.
    """
    if w <= 0 or h <= 0:
        return 0,0
    width_is_longer = w >= h
    side_long, side_short = (w,h) if width_is_longer else (h,w)
    # since the solutions for angle, -angle and 180-angle are all the same,
    # if suffices to look at the first quadrant and the absolute values of sin,cos:
    sin_a, cos_a = abs(math.sin(angle)), abs(math.cos(angle))
    if side_short <= 2.*sin_a*cos_a*side_long or abs(sin_a-cos_a) < 1e-10:
        # half constrained case: two crop corners touch the longer side,
        #   the other two corners are on the mid-line parallel to the longer line
        x = 0.5*side_short
        wr,hr = (x/sin_a,x/cos_a) if width_is_longer else (x/cos_a,x/sin_a)
    else:
        # fully constrained case: crop touches all 4 sides
        cos_2a = cos_a*cos_a - sin_a*sin_a
        wr,hr = (w*cos_a - h*sin_a)/cos_2a, (h*cos_a - w*sin_a)/cos_2a
    return wr,hr
#clip with perped isothetic rect algorithm (inefficient) instead of calculated max dimensions
def rotate_cropToMaxArea_isotheticRect(myimage, angle_counterclockwise):
    h, w = myimage.shape[:2]
    tl, tr, bl, br = [-h/2,-w/2], [h/2,-w/2], [-h/2, w/2], [h/2, w/2]
    new_tl, new_tr, new_bl, new_br = tuple(map(lambda x: np.array(rotate_centered_point_byAngle(x, angle_counterclockwise)), [tl, tr, bl, br]))
    #
    pointslist = orderPoints(np.array([new_tl, new_tr, new_bl, new_br]))
    pointslist = np.round(pointslist, 1)
    #newcorners = get_isothetic_rect.findLargestRectangle_ofPerpedQuadrilateral(pointslist)
    newcorners = my_maxrect(pointslist)
        #this line makes it about 40x slower than the other one.
    newcorners = np.round(newcorners, 1)
    #
    rotated = rotate_nocrop(myimage, angle_counterclockwise)
    h, w = rotated.shape[0:2]
    cX, cY = (w / 2, h / 2)
    newcorners += np.array([cY, cX])
    newcorners = np.round(newcorners).astype(int)
    y1, y2 = np.min(newcorners[:, 0]), np.max(newcorners[:, 0])
    x1, x2 = np.min(newcorners[:, 1]), np.max(newcorners[:, 1])
    return rotated[y1:y2, x1:x2]
def rotate_centered_point_byAngle(mypoint_fromcenter, angle_counterclockwise):
    oldX, oldY = mypoint_fromcenter[1], mypoint_fromcenter[0]
    sinT, cosT = math.sin(math.radians(angle_counterclockwise)), math.cos(math.radians(angle_counterclockwise))
    rotatedX = cosT*oldX - sinT*oldY
    rotatedY = sinT*oldX + cosT*oldY
    return [rotatedY, rotatedX]
#

def flipImage_horizontal(myimage):
    #mycorners[:, 0] -= myimage.shape[1]
    #mycorners[:, 0] *= -1
    myimage = cv2.flip(myimage, 1)
    return myimage
def flipImage_vertical(myimage):
    #mycorners[:, 1] -= myimage.shape[0]
    #mycorners[:, 1] *= -1
    myimage = cv2.flip(myimage, 0)
    return myimage
def rotate90_counterclockwise(myimage):
    return rotate_nocrop(myimage, 90)
def rotate90_clockwise(myimage):
    return rotate_nocrop(myimage, -90)

###################
##Stretch and Scale
##
def scale_maxSide_toMinDims(myimage, mindim_1, mindim_2):
    H, W = myimage.shape[0:2]
    longside = max(H, W)
    shortside = min(H, W)
    longtarget = max(mindim_1, mindim_2)
    shorttarget = min(mindim_1, mindim_2)
    scale_longside_tolongtarget = longtarget / longside
    scale_shortside_toshorttarget = shorttarget / shortside
    scalefactor = min(scale_longside_tolongtarget, scale_shortside_toshorttarget)
    myimage = stretchImage_byXYscalefactors(myimage, scalefactor, scalefactor)
    return myimage
def stretchImage_toSize(myimage, outshape):
    h_out, w_out = outshape
    H, W = myimage.shape[0:2]
    stretch_x = w_out/W
    stretch_y = h_out/H
    myimage = cv2.resize(myimage, (w_out, H), interpolation = getScaleInterp(stretch_x))
    myimage = cv2.resize(myimage, (w_out, h_out), interpolation = getScaleInterp(stretch_y))
    return myimage
def stretchImage_byXYscalefactors(myimage, stretch_x, stretch_y):
    myimage = cv2.resize(myimage, None, fx=stretch_x, fy=1, interpolation = getScaleInterp(stretch_x))
    myimage = cv2.resize(myimage, None, fx=1, fy=stretch_y, interpolation = getScaleInterp(stretch_y))
    #mycorners[:, 0] = mycorners[:, 0]*stretch_x
    #mycorners[:, 1] = mycorners[:, 1]*stretch_y
    return myimage
def getScaleInterp(scalefactor):
    if scalefactor < 1:
        return cv2.INTER_AREA
    else:
        return cv2.INTER_LINEAR

#####################################################
##fast 4-corner distort. map in corners to out corners with cv2
##
def fourCornerDistort(myimage, mycorners_in, mycorners_out, crop_blackspace = False, keep_alpha = False):
    isgray = isGray(myimage)
    if not crop_blackspace:
        if not isgray:
            myimage = cv2.cvtColor(myimage, cv2.COLOR_BGR2BGRA)
        else:
            myimage = cv2.cvtColor(myimage, cv2.COLOR_GRAY2BGRA)
    in_rect = mycorners_in.astype(np.float32)
    out_rect = mycorners_out.astype(np.float32)
    trans_matrix = cv2.getPerspectiveTransform(in_rect, out_rect)
    perped_image = cv2.warpPerspective(myimage, trans_matrix, (500, 500))
    if not crop_blackspace:
        cropped_image = cropPerped_alpha(perped_image)
    if not crop_blackspace and not keep_alpha:
        if not isgray:
            cropped_image = cv2.cvtColor(cropped_image, cv2.COLOR_BGRA2BGR)
        else:
            cropped_image = cv2.cvtColor(cropped_image, cv2.COLOR_BGRA2GRAY)
    return cropped_image
'''
def mybgratobgr(myimage):
    #~500x500: 1.2 seconds for 100 with this, vs 0.86 seconds for 100 with cv2's cvtColor using BGRA2BGR. So use cv2.
    myimage[:,:,0] = np.where(myimage[:,:,3] == 0., np.ones(myimage.shape[0:2]), myimage[:, :, 0])
    myimage[:,:,1] = np.where(myimage[:,:,3] == 0., np.ones(myimage.shape[0:2]), myimage[:, :, 1])
    myimage[:,:,2] = np.where(myimage[:,:,3] == 0., np.ones(myimage.shape[0:2]), myimage[:, :, 2])
    myimage = myimage[:,:,:3]
    return myimage
'''

#####################################################
##Perspective distort with yaw, pitch, roll, distance
##
'''
#let's test this...
quad_corners = np.array([[709., 252.], [250., 250.], [251., 633.], [622., 696.]])
mycorners = np.array([[709., 252.], [250., 250.], [251., 633.], [622., 696.]])
roll, pitch, yaw, ndist = 5,10,15,200
'''
def perspectiveDistort_cropWithAlpha(myimage, mycorners, roll,pitch,yaw,ndist, crop_blackspace = True, background = None, keep_alpha = True):
    isgray = isGray(myimage)
    if not crop_blackspace:
        if not isgray:
            myimage = cv2.cvtColor(myimage, cv2.COLOR_BGR2BGRA)
        else:
            myimage = cv2.cvtColor(myimage, cv2.COLOR_GRAY2BGRA)
    #we're just going to crop gray with black...
    newcorners = trans.getNewPointsList_forPointsList(mycorners, roll, pitch, yaw, ndist)
    in_rect = mycorners.astype(np.float32)
    #out_rect = newcorners.astype(np.float32) + 250.
    out_rect = newcorners.astype(np.float32) + np.max(newcorners)/2.
    trans_matrix = cv2.getPerspectiveTransform(in_rect, out_rect)
    #perped_image = cv2.warpPerspective(myimage, trans_matrix, (myimage.shape[0]+500, myimage.shape[1]+500))
    perped_image = cv2.warpPerspective(myimage, trans_matrix, (myimage.shape[0]+np.max(newcorners), myimage.shape[1]+np.max(newcorners)))
    #finish def get_rect_shaveBorders
    #cropped_image = cropPerped(perped_image)
    if not crop_blackspace:
        #if not isgray:
            #cropped_image = cropPerped(perped_image)
            #cropped_image = cropPerped_alpha(perped_image)
        #else:
        #    cropped_image = cropPerped(perped_image)
            #2018-05-07-0635-22 this is faster, but it doesn't allow for effective background insertion...
        cropped_image = cropPerped_alpha(perped_image)
    if crop_blackspace:
        #1) store and perp the boundary of the original image (assuming all points within the original image are valid object points.
        #2) find the coordinates of the largest area rectangle using points on that boundary.
        #3) crop the image to that rectangle.
        bound_corners = getBoundaryCorners(myimage, True)
        quad_corners = cv2.perspectiveTransform(np.float32([bound_corners]), trans_matrix)[0]
        #still have to use a hard algorithm to get this.
        #... my get_rect thing with the double search.
        quad_corners = orderPoints(quad_corners)
        #
        #max_rect = get_isothetic_rect.findLargestRectangle_ofPerpedQuadrilateral(quad_corners)
        max_rect = my_maxrect(quad_corners)
            #0.027 seconds. yep.
        max_rect = np.round(max_rect).astype(int)
        max_rect_corners = np.array([[np.min(max_rect[:,0]), np.min(max_rect[:,1])], [np.max(max_rect[:,0]), np.max(max_rect[:,1])]])
        cropped_image = cropImage(perped_image, max_rect_corners[0][0], max_rect_corners[0][1], max_rect_corners[1][0] - max_rect_corners[0][0], max_rect_corners[1][1] - max_rect_corners[0][1])
    #now add background
    if not crop_blackspace and not keep_alpha:
        if not isgray:
            cropped_image = cv2.cvtColor(cropped_image, cv2.COLOR_BGRA2BGR)
        else:
            cropped_image = cv2.cvtColor(cropped_image, cv2.COLOR_BGRA2GRAY)
    return cropped_image
#
def getBoundaryCorners(myimage, swap_corners = False):
    bound_corners = np.array([[0,0],[0,myimage.shape[0]],[myimage.shape[1],0],[myimage.shape[1],myimage.shape[0]]])
    if swap_corners:
        temp = bound_corners[3].copy()
        bound_corners[3] = bound_corners[2]
        bound_corners[2] = temp
    return bound_corners
def cropPerped_alpha(myimage):
    #gray = cv2.cvtColor(myimage,cv2.COLOR_BGR2GRAY)
    #isgray = isGray(myimage)
    #if isgray:
    #    myimage = cv2.cvtColor(myimage, cv2.COLOR_GRAY2BGRA)
    x,y,x2,y2 = findNonZeroAlphaEdges(myimage)
    crop = myimage[y:(y2+1),x:(x2+1)]
    #if isgray:
    #    crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGRA)
    return crop
def findNonZeroAlphaEdges(perped_image):
    max_rows = np.array(list(map(np.max, perped_image[:,:,3])))
    nonzero_rows = np.nonzero(max_rows)[0]
    if len(nonzero_rows) == 0:
        print("shit is gonna go down here, because this function always expects there to be padding on both sides.")
    else:
        y_min = nonzero_rows[0]
        y_max = nonzero_rows[-1]
    max_cols = np.array(list(map(np.max, np.swapaxes(perped_image, 0, 1)[:,:,3])))
    nonzero_cols = np.nonzero(max_cols)[0]
    x_min = nonzero_cols[0]
    x_max = nonzero_cols[-1]
    return x_min, y_min, x_max, y_max
def cropPerped(myimage):
    isgray = isGray(myimage)
    if not isgray:
        gray = cv2.cvtColor(myimage, cv2.COLOR_BGR2GRAY)
    else:
        gray = myimage
    x,y,x2,y2 = findNonBlackEdges(gray)
    crop = myimage[y:(y2+1),x:(x2+1)]
    return crop
def findNonBlackEdges(grayimage):
    max_rows = np.array(list(map(np.max, grayimage)))
    nonzero_rows = np.nonzero(max_rows)[0]
    y_min = nonzero_rows[0]
    y_max = nonzero_rows[-1]
    max_cols = np.array(list(map(np.max, grayimage.transpose())))
    nonzero_cols = np.nonzero(max_cols)[0]
    x_min = nonzero_cols[0]
    x_max = nonzero_cols[-1]
    return x_min, y_min, x_max, y_max
#
def cropWhitePadding(myimage):
    isgray = isGray(myimage)
    if not isgray:
        gray = cv2.cvtColor(myimage, cv2.COLOR_BGR2GRAY)
    else:
        gray = myimage
    x,y,x2,y2 = findNonWhiteEdges(gray)
    crop = myimage[y:(y2+1),x:(x2+1)]
    return crop
def findNonWhiteEdges(grayimage):
    min_rows = np.array(list(map(np.min, grayimage)))
    nonzero_rows = np.where(min_rows != 255)[0]
    y_min = nonzero_rows[0]
    y_max = nonzero_rows[-1]
    min_cols = np.array(list(map(np.min, grayimage.transpose())))
    nonzero_cols = np.where(min_cols != 255)[0]
    x_min = nonzero_cols[0]
    x_max = nonzero_cols[-1]
    return x_min, y_min, x_max, y_max

####################
##crop and translate
##
def cropImage(myimage, topleft_corner_x, topleft_corner_y, width, height):
    #only crop positive. Can't increase image size.
    topleft_corner_x = max(0, topleft_corner_x)
    topleft_corner_y = max(0, topleft_corner_y)
    bottomright_corner_x = min(myimage.shape[1], width + topleft_corner_x)
    bottomright_corner_y = min(myimage.shape[0], height + topleft_corner_y)
    #
    if width <= 0 or height <= 0:
        raise Exception('cropping to zero or negative image size.')
    #mycorners[:, 0] -= topleft_corner_x
    #mycorners[:, 1] -= topleft_corner_y
    myimage = myimage[topleft_corner_y:bottomright_corner_y, topleft_corner_x:bottomright_corner_x]
    return myimage

def translateImage(myimage, pixels_right, pixels_down):
    #it's basically crop pixels_right from the right and pixels_down from the top?
    myimage = cropImage(myimage, max(0,-pixels_right), max(0,-pixels_down), myimage.shape[1] - abs(pixels_right), myimage.shape[0] - abs(pixels_down))
    return myimage

################
##Brightness, contrast, gamma, saturation, color tweaks
##[][][] next up: write image brightness/contrast/noise filters

def tweak_brightness_hsv(myimage, bright = 127):
    hsv = cv2.cvtColor(myimage, cv2.COLOR_BGR2HSV)
    bright_channel = hsv[:,:,2]
    if bright >= 0:
        bright_channel = np.where(bright_channel <= 255 - bright, bright_channel + bright, 255)
    else:
        bright_channel = np.where(bright_channel > -bright, bright_channel + bright, 0)
    hsv[:,:,2] = bright_channel
    outimage = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return outimage
#[][][] do a levels brightness like the one in GIMP or ImageMagick
    #What brightness is doing in GIMP, is it sets the black output level to +brightness when you do a positive brightness, and sets the white output level to 255 - brightness when you do a negative brightness.
def brightness_contrast(myimage, brightness = 0, contrast = 1.0, gamma = 1.0):
    outimage = myimage.astype(float)
    if brightness >= 0:
        outimage = outimage * (255. - brightness) / 255.
        outimage = (outimage - 127.5) * contrast + 127.5
        outimage = np.clip(outimage + brightness, 0, 255)
    else:
        outimage = (outimage - 127.5) * contrast + 127.5
        outimage *= (255 + brightness) / 255.
        outimage = np.clip(outimage, 0, 255)
    outimage = outimage.astype("uint8")
    return outimage
def lighting(myimage, brightness=0, contrast=1):
    ''' adjusts image's balance and contrast'''
    #brightness between -0.8 and 0.6 looks reasonable.
    #contrast between 1 and 3 looks reasonable; normalization cancels out between 0 and 1, making the output image look the same.
    if brightness==0 and contrast==1: return myimage
    mu = np.average(myimage)
    return np.clip((myimage-mu)*contrast+mu+brightness,0.,1.).astype(np.float32)
def clip_bottom_percent_black(myimage, minusblackpercent):
    return (myimage*(1. + minusblackpercent) - (minusblackpercent)*255.).astype("uint8")
def clip_top_percent_white(myimage, minuswhitepercent):
    return (myimage*(1. + minuswhitepercent)).astype("uint8")
#[][][]still not sure how the contrast works, if I want it to work like GIMP. It's not clear how I should map from the scalar to the levels clip values.
'''
def invert_brightness_with_histogram_stretch(myimage):
    #There are several ways to handle this.
        #1: find which end is closer: image min intensity to pure black, or image max intensity to pure white.
        #2: scale the numbers so the closer one hits the endpoint
        #3: scale on the other end so both ends hit the endpoint
    #or this way
        #find the range of the colors, stretch the entire range to 255, and recenter it.
    #or this way
        #move the leftmost point to 0, then scale so it stretches to 255.
    min_intensity = np.min(myimage)
    myimage = myimage.astype(int) - min_intensity
    max_intensity = np.max(myimage)
    if max_intensity != 0:
        myimage = myimage.astype(float) * 255./max_intensity
    myimage = np.round(myimage).astype("uint8")
    return myimage
'''
''' [][][] write this
def tweak_contrast(myimage, contrast):
    hsv = cv2.cvtColor(myimage, cv2.COLOR_BGR2HSV)
    bright_channel = hsv[:,:,2]
    if bright >= 0:
        bright_channel = np.where(bright_channel <= 255 - bright, bright_channel + bright, 255)
    else:
        bright_channel = np.where(bright_channel > -bright, bright_channel + bright, 0)
    hsv[:,:,2] = bright_channel
    outimage = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return outimage
'''

def apply_CLAHE(myimage, cliplimit = 2.0, tilegridsize = (8,8)): #values of 0.x-2.0 seem alright. 0, negative, and big values look bad.
    if myimage.dtype.name != 'uint8':
        print("error: apply_CLAHE expects uint8 dtype.")
        return
    if isGray(myimage):
        return apply_CLAHE_toGrayscale(myimage, cliplimit, tilegridsize)
    clahe = cv2.createCLAHE(clipLimit = cliplimit, tileGridSize = tilegridsize)
    #if len(myimage.shape) < 3:
    #    myimage = cv2.cvtColor(myimage, cv2.COLOR_GRAY2BGR)
    lab = cv2.cvtColor(myimage, cv2.COLOR_BGR2LAB)
    lab_planes = cv2.split(lab)
    lab_planes[0] = clahe.apply(lab_planes[0])
    lab = cv2.merge(lab_planes)
    outimage = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return outimage
def apply_CLAHE_HLS(myimage, cliplimit = 2.0, tilegridsize = (8,8)): #values of 0.x-2.0 seem alright. 0, negative, and big values look bad.
    clahe = cv2.createCLAHE(clipLimit = cliplimit, tileGridSize = tilegridsize)
    #if len(myimage.shape) < 3:
    #    myimage = cv2.cvtColor(myimage, cv2.COLOR_GRAY2BGR)
    if myimage.dtype.name != 'uint8':
        print("error: apply_CLAHE expects uint8 dtype.")
        return
    hls = cv2.cvtColor(myimage, cv2.COLOR_BGR2HLS)
    hls_planes = cv2.split(hls)
    hls_planes[1] = clahe.apply(hls_planes[1])
    hls = cv2.merge(hls_planes)
    outimage = cv2.cvtColor(hls, cv2.COLOR_HLS2BGR)
    return outimage
def apply_CLAHE_toGrayscale(myimage, cliplimit = 2.0, tilegridsize = (8,8)): #values of 0.x-2.0 seem alright. 0, negative, and big values look bad.
    if myimage.dtype.name != 'uint8':
        print("error: apply_CLAHE expects uint8 dtype.")
        return
    clahe = cv2.createCLAHE(clipLimit = cliplimit, tileGridSize = tilegridsize)
    outimage = clahe.apply(myimage)
    return outimage
def CUCUU(myimage):
    myimage = recon(myimage)
    myimage = apply_CLAHE(myimage, 2.0)
    myimage = tweak_saturation(myimage, 0.2)
    myimage = unsharp_mask(myimage, radius = 9, sigma = 6.0, gain = 0.5, threshold = 0.00)
    myimage = apply_CLAHE(myimage, 2.0)
    myimage = tweak_saturation(myimage, 0.2)
    myimage = unsharp_mask(myimage, radius = 9, sigma = 6.0, gain = 0.5, threshold = 0.00)
    myimage = unsharp_mask(myimage, radius = 9, sigma = 6.0, gain = 0.5, threshold = 0.00)
    return fastfloat(myimage)
def CUU(myimage):
    myimage = recon(myimage)
    myimage = apply_CLAHE(myimage, 2.0)
    myimage = tweak_saturation(myimage, 0.2)
    myimage = unsharp_mask(myimage, radius = 9, sigma = 6.0, gain = 0.5, threshold = 0.00)
    myimage = clip_bottom_percent_black(myimage, -0.4)
    myimage = tweak_gamma(myimage, 0.6)
    myimage = unsharp_mask(myimage, radius = 9, sigma = 6.0, gain = 0.5, threshold = 0.00)
    #myimage = cv2.cvtColor(myimage, cv2.COLOR_BGR2GRAY)
    return fastfloat(myimage)

def tweak_gamma(myimage, gamma=1.0):
    invGamma = 1.0/gamma
    table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0,256)]).astype(np.uint8)
    return cv2.LUT(myimage, table)
#also weird: high negative gamma, low negative gamma, low positive gamma
'''
def trip_sharpred(myimage):
    mygauss = cv2.GaussianBlur(myimage, (9, 9), 10.0)
    return tweak_gamma(myimage, -100)*420 - mygauss*100
def gauss_acidtrip(myimage):
    mygauss = cv2.GaussianBlur(myimage, (9, 9), 6.0)
    trippy = mygauss - myimage
    showImage(trippy)
    return trippy
'''

def tweak_saturation(myimage, sat_jack = 0.0):
    if isGray(myimage):
        #myimage = cv2.cvtColor(myimage, cv2.COLOR_GRAY2BGR)
        #just don't tweak gray images. it does nothing.
        return myimage
    hsv = cv2.cvtColor(myimage, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    s = s.astype(np.int32)
    #s = (s + 70) % 255 #no. multiply.
    s = np.clip(s*(1.+sat_jack), 0, 255)
    s = s.astype("uint8")
    hsv_out = cv2.merge((h, s, v))
    outimage = cv2.cvtColor(hsv_out, cv2.COLOR_HSV2BGR)
    return outimage

###################
##Blur and "I wish deblur worked but actually that's really hard"
##
def blurImage(myimage, blur_x, blur_y):
    return cv2.blur(myimage, (blur_x, blur_y))
def loadkernel(imagename = "kernel.png"):
    myimage = cv2.imread(imagename, cv2.IMREAD_UNCHANGED)
    y = myimage.copy()
    if len(y.shape) == 3:
        yg = cv2.cvtColor(y, cv2.COLOR_RGB2GRAY)
    else:
        yg = y.copy()
    #yg = (yg.astype(float)/255.)
    yg = fastfloat(yg)
    return yg
def blurWithKernel_smart(myimage, kernel):
    return padAndConvolve_otf(myimage, kernel)
def padAndConvolve_otf(image, kernel):
    k_h, k_w = kernel.shape
    in_h, in_w, in_d = image.shape
    image_pad = np.pad(image, ((k_h//2, k_h//2), (k_w//2, k_w//2), (0,0)), "edge")
        #[][][]how do you know this is optimal padding?
    F_image = np.fft.fft2(image_pad, axes=(0,1))
    otf_kernel = psf2otf(kernel, image_pad.shape[0:2])
    otf_kernel = np.asarray(in_d * [otf_kernel.T]).T
    out_image = np.real(np.fft.ifft2(F_image*otf_kernel, axes = (0,1)))
    out_image = out_image[k_h//2:in_h+k_h//2, k_w//2:in_w+k_w//2, :]
    return out_image
def repmat(arr, D):
    return np.asarray(D * [arr.T]).T #repeat D times.
''' #any decent non-blind deconvolution? nope. good luck with that.[][][][][][]
from wrap_boundary_liu import wrap_boundary_liu
from opt_fft_size import opt_fft_size
def Nabla_h(I):
    result = np.roll(I, -1, axis=1) - I
    result[:, -1] = result[:, -2] + (result[:, -2] - result[:, -3])
    return result
def Nabla_v(I):
    result = np.roll(I, -1, axis=0) - I
    result[-1, :] = result[-2, :] + (result[-2, :] - result[-3, :])
    return result

def EPS(V):
    return 1/2 * (Nabla(V) + Nabla(V.T).T)
def Nabla(I):
    diff_h = Nabla_h(I)
    diff_v = Nabla_v(I)
    return np.sqrt(diff_h**2 + diff_v**2)
'''

def gkern(kernlen=21, nsig=3):
    """Returns a 2D Gaussian kernel array.""" #https://stackoverflow.com/questions/29731726/how-to-calculate-a-gaussian-kernel-matrix-efficiently-in-numpy
    interval = (2*nsig+1.)/(kernlen)
    x = np.linspace(-nsig-interval/2., nsig+interval/2., kernlen+1)
    kern1d = np.diff(scipy.stats.norm.cdf(x))
    kernel_raw = np.sqrt(np.outer(kern1d, kern1d))
    kernel = kernel_raw/kernel_raw.sum()
    return kernel

#def gaussBlurImage(myimage):
    #cv2.GaussianBlur(myimage, (X, Y), sigmaX, sigmaY)

def medianBlurImage(myimage, diameter):
    return cv2.medianBlur(myimage, diameter)

def bilateralBlurImage(myimage, diameter, sigmaColor, sigmaSpace):
    #sigmaSpace probably has to be at least 70
    #sigmaColor < 70: little blur, >255: lots of blur
    return cv2.bilateralFilter(myimage, diameter, sigmaColor, sigmaSpace)

#def boxBlurImage()
#def fastBlurImage(myimage, )

def motionBlurImage(myimage, offset, angle):
    kernel_motion_blur = np.zeros((offset, offset))
    kernel_motion_blur[int((offset-1)/2), :] = np.ones(offset)
    kernel_motion_blur = kernel_motion_blur / offset
    #how do I rotate the kernel?
    blur_output = cv2.filter2D(myimage, -1, kernel_motion_blur)
    #[][][]
    return

def motionBlurImage_simpleKernel(myimage, offset):
    kernel_motion_blur = np.zeros((offset, offset))
    kernel_motion_blur[int((offset-1)/2), :] = np.ones(offset)
    kernel_motion_blur = kernel_motion_blur / offset
    blur_output = cv2.filter2D(myimage, -1, kernel_motion_blur)
    return blur_output

from skimage import color, restoration
from scipy.signal import convolve2d
#[][][] write this?
'''
def deblurImage(myimage):
    #showImage(cv2.addWeighted(myimage, 0.3, blur_output, 0.7, 1))
    gray = color.rgb2gray(myimage) #between 0 and 1
    #psf = np.ones((17,17)) / 289
    #conv_img = convolve2d(gray, psf, 'same')
    conv_img_2 = conv_img + 0.1*conv_img.std()*np.random.standard_normal(conv_img.shape)
    deconvolved_img = restoration.wiener(conv_img_2, psf, 1100)
'''
def deblurImage_fail(myimage, kernelsize):
    #showImage(cv2.addWeighted(myimage, 0.3, blur_output, 0.7, 1))
    #gray = color.rgb2gray(myimage) #between 0 and 1
    #psf = np.ones((17,17)) / 289
    #conv_img = convolve2d(gray, psf, 'same')
    #floatim = myimage.astype(float)/255.
    #r, g, b = floatim[:, :, 0], floatim[:, :, 1], floatim[:, :, 2]
    #r, g, b = cv2.split(myimage.astype(float)/255.)
    r, g, b = cv2.split(fastfloat(myimage))
    r_conv, g_conv, b_conv = tuple(map(lambda x: wiener1d(x, kernelsize), [r, g, b]))
    #conv_img = convolve2d(gray, psf, 'same')
    #conv_img_2 = conv_img + 0.1*conv_img.std()*np.random.standard_normal(conv_img.shape)
    #conv_img_2 = conv_img + 0.1*conv_img.std()*np.random.standard_normal(conv_img.shape)
    #deconvolved_img = restoration.wiener(conv_img_2, psf, 1100)
    myimage = np.clip(np.round(cv2.merge((r_conv, g_conv, b_conv)) * 255.), 0, 255).astype("uint8")
    return myimage
def wiener1d(myimage1d, kernelsize):
    psf = np.ones((kernelsize,kernelsize)) / kernelsize**2
    conv_img = convolve2d(myimage1d, psf, 'same')
    conv_img += 0.1*conv_img.std()*np.random.standard_normal(conv_img.shape)
    #deconvolved_img = restoration.unsupervised_wiener(conv_img_2, psf)[0]
    deconvolved_img = restoration.unsupervised_wiener(conv_img, psf)[0]
    return deconvolved_img
#
#https://github.com/prittt/AdaptiveWienerFilter
def wiener_custom(myimage_2d, kernel):
    #n, m = kernel
    n, m = ((np.array(kernel) - 1 ) / 2).astype(int)
    #myimage_float = myimage_2d.astype(float) / 255.
    myimage_float = fastfloat(myimage_2d)
    '''
    region_0_0 = myimage_float[0*n:1*n, 0*m:1*m]
    mu_0_0 = 1./(n*m) * np.sum(region_0_0)
    sigma_squared_0_0 = 1/(n*m) * (np.sum(np.square(region_0_0)) - mu_0_0**2)
    #«If the noise variance is not given, the function uses the average of all the local estimated variances.»
    noise_variance_squared
    region_0_0_updated = mu_0_0 + max(0, sigma_squared - noise_variance_squared)/max(sigma_squared, noise_variance_squared) * (region_0_0 - mu_0_0)
    '''
    noise_variance = (computeLocalAverageVariance(myimage_float, kernel))
    rows, cols = myimage_float.shape
    for i in range(rows):
        for j in range(cols):
            low_y = max(i-n, 0)
            high_y = min(i+n+1, rows)
            low_x = max(j-m, 0)
            high_x = min(j+m+1, cols)
            thisneighborhood = myimage_float[low_y:high_y, low_x:high_x]
            #thissize = (high_y - low_y)*(high_x - low_x)
            #thissize = np.product(thisneighborhood.shape)
            #mu = 1./(thissize) * np.sum(thisneighborhood)
            #sigma_squared = 1/(thissize) * (np.sum(np.square(thisneighborhood)) - mu**2)
            mu = np.mean(thisneighborhood)
            sigma_squared = np.var(thisneighborhood)
            outpixel = mu + max(0, sigma_squared - noise_variance)/max(sigma_squared, noise_variance) * (myimage_float[i, j] - mu)
            myimage_float[i, j] = outpixel
    myimage_reconstructed = np.clip(myimage_float*255., 0, 255).astype("uint8")
    return myimage_reconstructed
#def compute_localAverageNoiseVariance(myimage_2d, kernel):
def computeLocalAverageVariance(myimage_2d, kernel):
    #kernel has odd dimensions
    n, m = ((np.array(kernel) - 1 ) / 2).astype(int)
    ###[][][]meshgrid = np.mgrid[0:100].reshape((10,10))
    sum = 0.
    num_regions = 0
    rows, cols = myimage_2d.shape
    for i in range(rows):
        for j in range(cols):
            thisneighborhood = myimage_2d[max(i-n, 0):min(i+n+1, rows), max(j-m, 0):min(j+m+1, cols)]
            sum += np.var(thisneighborhood)
            num_regions += 1
    return sum/num_regions
#for a 341x341 image:
#myimage = cv2.imread("test.png")
#gray = cv2.cvtColor(myimage, cv2.COLOR_BGR2GRAY)
'''
time_start = time.time()
#xxx = getAllLocalNeighborhoods(myimage.astype(float)/255., (3,5))
#xxx = computeLocalAverageVariance(myimage.astype(float)/255., (3,5))
outto = wiener_custom(gray, (5,5))
time_end = time.time()
print(round(time_end - time_start, 2), "seconds to deweiner the image.")
    #6.5-7.0 seconds
#print(round(time_end - time_start, 2), "seconds to loop through and get mean local variance.")
    #3.01 seconds.
#np.mgrid[-1:1:1j*N_X, -1:1:1j*N_Y]
#showImage(deblurImage_fail(myimage, 5), "test_wiener_5.jpg")
'''

################
##sharpen!
def unsharp_mask(myimage, radius = 9, sigma = 6.0, gain = 0.5, threshold = 0.01):
    mygauss = cv2.GaussianBlur(myimage, (radius, radius), sigma)
    unsharp_image = cv2.addWeighted(myimage, 1+gain, mygauss, -gain, 0, mygauss)
    if threshold == 0.:
        unsharp_masked = unsharp_image
    else:
        maskit = np.greater(np.abs(myimage.astype(int) - mygauss.astype(int)), threshold)
        unsharp_masked = np.where(maskit, unsharp_image, myimage)
    return unsharp_masked

##################
##Noise and stuff
##[][][]I don't have shadows and lens flare

"""
#https://stackoverflow.com/questions/22937589/how-to-add-noise-gaussian-salt-and-pepper-etc-to-image-in-python-with-opencv/30609854
def addImageNoise(image, noise_type):
    if noise_type == "gauss": #meh
        row,col,ch= image.shape
        mean = 0
        var = 0.1
        sigma = var**0.5
        gauss = np.random.normal(mean,sigma,(row,col,ch))
        gauss = gauss.reshape(row,col,ch)
        noisy = image + gauss
        return noisy
    elif noise_type == "s&p": #ok.
        row,col,ch = image.shape
        s_vs_p = 0.5
        amount = 0.004
        out = np.copy(image)
        # Salt mode
        num_salt = np.ceil(amount * image.size * s_vs_p)
        #coords = [np.random.randint(0, i - 1, int(num_salt)) for i in image.shape]
        coords = [np.random.randint(0, i, int(num_salt)) for i in image.shape]
        out[coords] = 1
        # Pepper mode
        num_pepper = np.ceil(amount* image.size * (1. - s_vs_p))
        #coords = [np.random.randint(0, i - 1, int(num_pepper)) for i in image.shape]
        coords = [np.random.randint(0, i, int(num_pepper)) for i in image.shape]
        out[coords] = 0
        return out
    elif noise_type == "poisson": #meh.
        vals = len(np.unique(image))
        vals = 2 ** np.ceil(np.log2(vals))
        noisy = np.random.poisson(image * vals) / float(vals)
        return noisy
    elif noise_type == "speckle": #very noisy
        row,col,ch = image.shape
        gauss = np.random.randn(row,col,ch)
        gauss = gauss.reshape(row,col,ch)
        noisy = image + image * gauss
        return noisy
"""
def add_saltPepperNoise(myimage, prob = 0.02):
    isuint = myimage.dtype.name == "uint8"
    is3d = len(myimage.shape) > 2
    if is3d:
        D = myimage.shape[2]
    if isuint:
        output = np.zeros(myimage.shape,np.uint8)
    else:
        output = np.zeros(myimage.shape)
    rands = np.random.random(myimage.shape[0:2])
    if is3d:
        rands = np.dstack([rands]*D)
    myimage_withblacknoise = np.where(rands < prob, np.zeros(output.shape), myimage)
    if isuint:
        output = np.where(rands > 1 - prob, 255*np.ones(output.shape), myimage_withblacknoise)
    else:
        output = np.where(rands > 1 - prob, 1.0*np.ones(output.shape), myimage_withblacknoise)
    return output
def add_gaussianNoise(myimage, sigma = 0.32):
    gauss_noise = np.random.normal(0.0, sigma, myimage.shape)
    #return cv2.normalize(myimage + gauss_noise, 0.0, 1.0, cv2.NORM_MINMAX)
        #makes it black? oh, it must have dst=dst or it doesn't work right.
    dst = np.zeros(myimage.shape)
    return cv2.normalize(myimage + gauss_noise, dst = dst, alpha = 0.0, beta = 1.0, norm_type = cv2.NORM_MINMAX)

''' #sample cool edit
myimage = cv2.imread("test.png")
out = tweak_gamma(myimage, -100.0)
#this looks yellow,red,black explosion-y. I want to change the yellow/red/orange to another color scheme.
'''

#################
##dither stuff
def ctypes_ditherVarcoBreak(myimage_orig, mylib):
    myimage = myimage_orig.copy()
    imageisgray = (len(myimage.shape) == 2)
    if imageisgray:
        myimage = myimage.reshape((myimage.shape[0], myimage.shape[1], 1))
    for c in range(myimage.shape[2]):
        thischannel = myimage[:,:,c].copy()
        myimage_pointers = [np.ctypeslib.as_ctypes(x) for x in thischannel]
        myimage_pointers = (POINTER(c_double) * thischannel.shape[0])(*myimage_pointers)
        mylib.dither_VarcoBreak(myimage_pointers, ctypes.c_int(thischannel.shape[0]), ctypes.c_int(thischannel.shape[1]), ctypes.c_double(2))
        myimage[:,:,c] = thischannel
    if imageisgray:
        myimage = myimage[:,:,0]
    return myimage
def ctypes_ditherVarcoBlue(myimage_orig, mylib):
    myimage = myimage_orig.copy()
    imageisgray = (len(myimage.shape) == 2)
    if imageisgray:
        myimage = myimage.reshape((myimage.shape[0], myimage.shape[1], 1))
    for c in range(myimage.shape[2]):
        thischannel = myimage[:,:,c].copy()
        myimage_pointers = [np.ctypeslib.as_ctypes(x) for x in thischannel]
        myimage_pointers = (POINTER(c_double) * thischannel.shape[0])(*myimage_pointers)
        mylib.dither_VarcoBlue(myimage_pointers, ctypes.c_int(thischannel.shape[0]), ctypes.c_int(thischannel.shape[1]), ctypes.c_double(2), ctypes.c_bool(False))
        myimage[:,:,c] = thischannel
    if imageisgray:
        myimage = myimage[:,:,0]
    return myimage