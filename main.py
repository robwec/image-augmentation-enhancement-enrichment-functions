from randomRPYD import randomRPYD
from generator import *

#[][][]2018-05-10-1509-34 more I want:
    #pixel jitter
    #center cropping
#myimage, grayim = loadim("test.png")
#myimage = cv2.imread("test.png")
#sshow(fit_aug_generator_croprotatestretch(myimage))
#[][][]maybe I should never crop?
def fit_aug_generator_croprotatestretch(myimage, model_imagesize = 250):
    rand_angle = np.random.random()*90 - 45
    myimage = rotate_cropToMaxArea_rotatedRect(myimage, rand_angle)
    flipit = np.random.choice(["noflip", "justhorizontal", "justvertical", "both"], p=[0.75, 0.10, 0.10, 0.05])
    if flipit == "justhorizontal":
        myimage = flipImage_horizontal(myimage)
    elif flipit == "justvertical":
        myimage = flipImage_vertical(myimage)
    elif flipit == "both":
        myimage = flipImage_horizontal(flipImage_vertical(myimage))
    #crop
    rand_skipcrop = np.random.choice([False, True], p = [0.7, 0.3])
    myimage, crop_params = g6_padCropTranslate(myimage, rand_skipcrop, pad = False)
    use_stretch = np.random.random() <= 0.30
    if use_stretch:
        stretch_x = (np.random.random()*8+7)/10
        stretch_y = (np.random.random()*8+7)/10
        myimage = stretchImage_byXYscalefactors(myimage, stretch_x, stretch_y)
        myimage = stretchImage_byXYscalefactors(myimage, (np.random.random()*8+7)/10, (np.random.random()*8+7)/10)
    myimage = g8_resizeToModelShape(myimage, model_imagesize, dither = False)
        #can possibly resize to larger shape
    myimage = recon(myimage)
    return myimage
def fit_aug_generator_centercrop_VAL(myimage, model_imagesize = 250, use_centercrop = True, fixed_centercrop = 1.2):
    if use_centercrop:
        rand_centcropzoom = 1+np.random.random()*1
        if fixed_centercrop:
            rand_centcropzoom = fixed_centercrop
        myimage = centerCrop(myimage, rand_centcropzoom)
    myimage = g8_resizeToModelShape(myimage, model_imagesize, dither = False)
    return myimage

#myimage, grayim = loadim(myimagename) #def loadim
#sshow(traingen_nocrops(myimage, preprocess_imagesize = 500, model_imagesize = 250, dither=True, alwayscroptolabel = False, RPYD = None))
#rotate_cropToMaxArea_rotatedRect(myimage, angle_counterclockwise)
representativeRPYDs = np.array([
    (0,0,0,500),
    (0,0,45,500),
    (0,0,-45,500),
    (0,0,90,500),
    (0,0,-90,500),
    (0,0,180,500),
    (30,0,20,500),
    (30,0,-20,500),
    (-45,0,0,600),
    (-45,30,0,600),
    (5,5,-20,400),
    (45,45,0,2500),
    (45,-45,0,2500),
    (-45,45,0,2500),
    (-45,-45,0,2500),
    (0,-45,0,500),
    (0,45,0,500),
    (45,0,0,500),
    (-45,0,0,500),
    (-45,0,55,1500)
])
#####################
def traingen_nocrops(myimage, preprocess_imagesize = 500, model_imagesize = 250, dither=True, alwayscroptolabel = False, nevercrop = False, RPYD = None, normalize = True):
    #channel 2 was: low noise, yes dither, random blur.
    myimage = g0_normalizeAndResizeToManagablePreprocessSize(myimage, preprocess_imagesize)
    isgray = isGray(myimage)
    if not isgray: #save time!
        myimage = fastfloat(grayscaleit(recon(myimage)))
        isgray = True
    #if isgray:
    #    myimage = fastfloat(cv2.cvtColor(recon(myimage), cv2.COLOR_GRAY2BGR))
    if nevercrop:
        rand_crop_sticker = False
    else:
        rand_crop_sticker = np.random.choice([False, True], p = [0.7, 0.3])
    if alwayscroptolabel or rand_crop_sticker:
        myimage = g1_cropToJustLabel(myimage)
    myimage = g2_addStickers(myimage)
        #[][][]2018-05-07-1927-59 it would also be cool if adding stickers added opacity.
    #rand_blur = np.random.choice([False, True], p = [0.85, 0.15]) #geez, this is hard to read
    rand_blur = np.random.choice([False, True], p = [0.97, 0.03])
    if rand_blur:
        myimage = g1_denoiseAndDeblur(myimage)
    myimage = g3_tweakColors(myimage)
    rand_shrink = np.random.choice([False, True], p = [0.97, 0.03])
    if rand_shrink:
        myimage = g1_shrinkAndGrow_toMakeArtifacts(myimage)
    if dither:
        myimage = CUCUU(myimage)
    else:  #[][][]should I always do this?
        rand_cucuu = np.random.choice([False, True], p = [0.6, 0.4])
        if rand_cucuu:
            myimage = CUCUU(myimage)
    if type(RPYD) == type(None):
        rand_userepresentative = np.random.choice([False, True], p = [0.93, 0.07])
        if rand_userepresentative:
            RPYD = representativeRPYDs[np.random.choice(range(len(representativeRPYDs)))]
        else:
            RPYD = randomRPYD()
    if nevercrop:
        rand_crop = False
    else:
        rand_crop = np.random.choice([False, True], p = [0.7, 0.3])
    myimage = g5_perpFlipDistort_givenRPYD(myimage, RPYD, cropit = rand_crop, keepalpha = True)
    #[][][]myimage, crop_params = g6_padCropTranslate(myimage, rand_crop)
        #do this in the fit generator.
    myimage, background_params = g6_fillBackground_alreadyTransAlphaed(myimage, rand_crop, None, isgray)
    rand_noise = np.random.choice(["none", "low", "high"], p = [0.8, 0.2, 0.0])
    if rand_noise != "none":
        if rand_noise == "low":
            noise_params = {"rand_sigma":0.05, "rand_salt":0.02}
        else:
            noise_params = {"rand_sigma":0.25, "rand_salt":0.05}
        #print("noise_params:", noise_params)
        myimage, _ = g6_addNoise(myimage, False, noise_params)
    ''' #this would also be done in the fit generator. It's easy.
    use_stretch = np.random.random() <= 0.95
    if use_stretch:
        stretch_x = (np.random.random()*8+7)/10
        stretch_y = (np.random.random()*8+7)/10
        myimage = stretchImage_byXYscalefactors(myimage, stretch_x, stretch_y)
        myimage = stretchImage_byXYscalefactors(myimage, (np.random.random()*8+7)/10, (np.random.random()*8+7)/10)
    '''
    myimage = g8_resizeToModelShape(myimage, model_imagesize, dither)
        #can possibly resize to larger shape
    #DITHER IS VARIABLE
    if not dither:
        myimage = g9_modelNormalizeImage(myimage, normalize = normalize)
    else:
        myimage = g10_ditherProc(myimage, model_imagesize)
    #
    return myimage

##############
##2018-05-05-1432-40 just get channel 2, WITHOUT the gradients, because I can generate those on the fly.
def my_test_generator_channel2(myimage, preprocess_imagesize = 500, model_imagesize = 250, dither = True, normalize = True):
    myimage = g0_normalizeAndResizeToManagablePreprocessSize(myimage, preprocess_imagesize)
        #[][][]this stretches the image...
    if dither:
        myimage = CUCUU(myimage)
    noise_params = {"rand_sigma":0.05, "rand_salt":0.02}
    myimage, _ = g6_addNoise(myimage, True, noise_params)
    myimage = g8_resizeToModelShape(myimage, model_imagesize, dither)
    if not dither:
        myimage = g9_modelNormalizeImage(myimage, normalize = normalize)
    else:
        myimage = g10_ditherProc(myimage, model_imagesize)
    #[][][]2018-05-07-1928-42 make variants of this and the train generator that don't dither.
    return myimage
#sshow(my_train_generator_channel2(myimage, preprocess_imagesize = 500, model_imagesize = 250, dither=False, alwayscroptolabel = False))
def my_train_generator_channel2(myimage, preprocess_imagesize = 500, model_imagesize = 250, dither=True, alwayscroptolabel = False, RPYD = None):
    #channel 2 was: low noise, yes dither, random blur.
    myimage = g0_normalizeAndResizeToManagablePreprocessSize(myimage, preprocess_imagesize)
    isgray = isGray(myimage)
    if not isgray: #save time!
        myimage = fastfloat(grayscaleit(recon(myimage)))
        isgray = True
    #if isgray:
    #    myimage = fastfloat(cv2.cvtColor(recon(myimage), cv2.COLOR_GRAY2BGR))
    rand_crop_sticker = np.random.choice([False, True], p = [0.7, 0.3])
    if alwayscroptolabel or rand_crop_sticker:
        myimage = g1_cropToJustLabel(myimage)
    myimage = g2_addStickers(myimage)
        #[][][]2018-05-07-1927-59 it would also be cool if adding stickers added opacity.
    ###[][][]2018-05-07-1518-19 let's add blur and high noise sometimes. Because why not?
    rand_blur = np.random.choice([False, True], p = [0.85, 0.15])
    if rand_blur:
        myimage = g1_denoiseAndDeblur(myimage)
    myimage = g3_tweakColors(myimage)
    rand_shrink = np.random.choice([False, True], p = [0.8, 0.2])
    if rand_shrink:
        myimage = g1_shrinkAndGrow_toMakeArtifacts(myimage)
    if dither:
        myimage = CUCUU(myimage)
    else:  #[][][]should I always do this?
        rand_cucuu = np.random.choice([False, True], p = [0.8, 0.2])
        if rand_cucuu:
            myimage = CUCUU(myimage)
    if type(RPYD) == type(None):
        RPYD = randomRPYD()
    rand_crop = np.random.choice([False, True], p = [0.7, 0.3])
    myimage = g5_perpFlipDistort_givenRPYD(myimage, RPYD, cropit = rand_crop, keepalpha = True)
    #myimage = g5_perpFlipDistort_givenRPYD(myimage, RPYD, cropit = np.random.choice([False, True], p = [0.7, 0.3]), keepalpha = True)
    myimage, crop_params = g6_padCropTranslate(myimage, rand_crop)
    myimage, background_params = g6_fillBackground_alreadyTransAlphaed(myimage, rand_crop, None, isgray)
    rand_noise = np.random.choice(["none", "low", "high"], p = [0.35, 0.6, 0.05])
    if rand_noise != "none":
        if rand_noise == "low":
            noise_params = {"rand_sigma":0.05, "rand_salt":0.02}
        else:
            noise_params = {"rand_sigma":0.25, "rand_salt":0.05}
        myimage, _ = g6_addNoise(myimage, False, noise_params)
    use_stretch = np.random.random() <= 0.95
    if use_stretch:
        stretch_x = (np.random.random()*8+7)/10
        stretch_y = (np.random.random()*8+7)/10
        myimage = stretchImage_byXYscalefactors(myimage, stretch_x, stretch_y)
        myimage = stretchImage_byXYscalefactors(myimage, (np.random.random()*8+7)/10, (np.random.random()*8+7)/10)
    myimage = g8_resizeToModelShape(myimage, model_imagesize, dither)
    #DITHER IS VARIABLE
    if not dither:
        myimage = g9_modelNormalizeImage(myimage)
    else:
        myimage = g10_ditherProc(myimage, model_imagesize)
    #
    #xgrad = XGradient(myimage)
    #ygrad = YGradient(myimage)
    return myimage
#import pdb
#####################
###2018-05-04-1353-05 more precise generators that make multi-channel images using the various edits
def my_test_generator_2(myimage, preprocess_imagesize = 500, model_imagesize = 250, verbose = False):
    #[][][]there's a slight discrepancy here, where test's channel 2 is no noise, but train's channel 2 is low noise.
    myimage = g0_normalizeAndResizeToManagablePreprocessSize(myimage, preprocess_imagesize)
    myimage_blur = g1_denoiseAndDeblur(myimage)
    myimage_dither = CUCUU(myimage)
    myimage_blur_dither = CUCUU(myimage_blur)
    #USE NOISE IS VARIABLE
    noise_params = {"rand_sigma":0.05, "rand_salt":0.02} #[][][]try and choose decent noise defaults for validation?
    myimage_noise, noise_params = g6_addNoise(myimage, True, noise_params)
    myimage_blur_noise, _ = g6_addNoise(myimage_blur, True, noise_params)
    myimage_dither_noise, _ = g6_addNoise(myimage_dither, True, noise_params)
    myimage_blur_dither_noise, _ = g6_addNoise(myimage_blur_dither, True, noise_params)
    #
    myimage = g8_resizeToModelShape(myimage, model_imagesize, False)
    myimage_blur = g8_resizeToModelShape(myimage_blur, model_imagesize, False)
    myimage_dither = g8_resizeToModelShape(myimage_dither, model_imagesize, True)
    myimage_blur_dither = g8_resizeToModelShape(myimage_blur_dither, model_imagesize, True)
    myimage_noise = g8_resizeToModelShape(myimage_noise, model_imagesize, False)
    myimage_blur_noise = g8_resizeToModelShape(myimage_blur_noise, model_imagesize, False)
    myimage_dither_noise = g8_resizeToModelShape(myimage_dither_noise, model_imagesize, True)
    myimage_blur_dither_noise = g8_resizeToModelShape(myimage_blur_dither_noise, model_imagesize, True)
    #DITHER IS VARIABLE
    myimage = g9_modelNormalizeImage(myimage)
    myimage_blur = g9_modelNormalizeImage(myimage_blur)
    myimage_noise = g9_modelNormalizeImage(myimage_noise)
    myimage_blur_noise = g9_modelNormalizeImage(myimage_blur_noise)
    #if not dither:
    #    myimage = g9_modelNormalizeImage(myimage)
    myimage_dither = g10_ditherProc(myimage_dither, model_imagesize)
    myimage_blur_dither = g10_ditherProc(myimage_blur_dither, model_imagesize)
    myimage_dither_noise = g10_ditherProc(myimage_dither_noise, model_imagesize)
    myimage_blur_dither_noise = g10_ditherProc(myimage_blur_dither_noise, model_imagesize)
    #yes, really
    xgrad = XGradient(myimage)
    ygrad = YGradient(myimage)
    #
    imagetuple = tuple(map(recon, [myimage, myimage_blur, myimage_dither, myimage_blur_dither, myimage_noise, myimage_blur_noise, myimage_dither_noise, myimage_blur_dither_noise, xgrad, ygrad]))
    #imageouts = np.stack(imagetuple, axis=0)
    imageouts = np.stack(imagetuple, axis=-1)
    if verbose:
        sshow(imageouts[:, :, 0], "test2_0_lownoise.jpg", False)
        sshow(imageouts[:, :, 1], "test2_1_lownoise_blur.jpg", False)
        sshow(imageouts[:, :, 2], "test2_2_dither.jpg", False)
        sshow(imageouts[:, :, 3], "test2_3_blur_dither.jpg", False)
        sshow(imageouts[:, :, 4], "test2_4_highnoise.jpg", False)
        sshow(imageouts[:, :, 5], "test2_5_blur_highnoise.jpg", False)
        sshow(imageouts[:, :, 6], "test2_6_dither_highnoise_noblur.jpg", False)
        sshow(imageouts[:, :, 7], "test2_7_blur_dither_noise.jpg", False)
    return imageouts
def my_train_generator_2(myimage, preprocess_imagesize = 500, model_imagesize = 250, verbose = False):
    #aspects of training:
        #should always perp the same way
        #what do I want returned?
            #dithered version
            #non-dithered version
            #heavy noise
            #light noise
            #pre-blur
            #no pre-blur
            #shrink artifacts vs no shrink artifacts.
            #I also want a version that crops the stock photo to just the sticker before perping.
        #that's 16 channels? Hmm, no artifacts, so that's still 8 channels. Bleh.
        #What would I do during validation?
            #would want dithered and non-dithered
            #would want blurred and non-blurred. This is to remove noise
            #WOULDN'T do the shrink->resize for artifacts. Those are either there or aren't.
            #would want light vs heavy noise? This is to cancel out other noise in the test image.
            #wouldn't do stickers, color tweaks (besides a version with CLAHE), pad/crop
    myimage = g0_normalizeAndResizeToManagablePreprocessSize(myimage, preprocess_imagesize)
    rand_crop_sticker = np.random.choice([False, True], p = [0.7, 0.3])
    if rand_crop_sticker:
        myimage = g1_cropToJustLabel(myimage)
    myimage = g2_addStickers(myimage)
    myimage_blur = g1_denoiseAndDeblur(myimage)
    #color tweaks
    myimage = g3_tweakColors(myimage)
    myimage_blur = g3_tweakColors(myimage_blur)
    rand_shrink = np.random.choice([False, True], p = [0.8, 0.2])
    if rand_shrink:
        myimage = g1_shrinkAndGrow_toMakeArtifacts(myimage)
        myimage_blur = g1_shrinkAndGrow_toMakeArtifacts(myimage_blur)
    myimage_dither = CUCUU(myimage)
    myimage_blur_dither = CUCUU(myimage_blur)
    #stickers
    ###perp
    #pitch,roll,yaw,ndist = randomRPYD()
    RPYD = randomRPYD()
    rand_crop = np.random.choice([False, True], p = [0.7, 0.3])
    myimage = g5_perpFlipDistort_givenRPYD(myimage, RPYD, cropit = rand_crop, keepalpha = True)
    myimage_blur = g5_perpFlipDistort_givenRPYD(myimage_blur, RPYD, cropit = rand_crop, keepalpha = True)
    myimage_dither = g5_perpFlipDistort_givenRPYD(myimage_dither, RPYD, cropit = rand_crop, keepalpha = True)
    myimage_blur_dither = g5_perpFlipDistort_givenRPYD(myimage_blur_dither, RPYD, cropit = rand_crop, keepalpha = True)
    #
    myimage, crop_params = g6_padCropTranslate(myimage, rand_crop)
    myimage_blur, _ = g6_padCropTranslate(myimage_blur, rand_crop, crop_params)
    myimage_dither, _ = g6_padCropTranslate(myimage_dither, rand_crop, crop_params)
    myimage_blur_dither, _ = g6_padCropTranslate(myimage_blur_dither, rand_crop, crop_params)
    #
    myimage, background_params = g6_fillBackground_alreadyTransAlphaed(myimage, rand_crop)
    myimage_blur, _ = g6_fillBackground_alreadyTransAlphaed(myimage_blur, rand_crop, background_params)
    myimage_dither, _ = g6_fillBackground_alreadyTransAlphaed(myimage_dither, rand_crop, background_params)
    myimage_blur_dither, _ = g6_fillBackground_alreadyTransAlphaed(myimage_blur_dither, rand_crop, background_params)
    #USE NOISE IS VARIABLE
    #[][][]or is it?
    high_noise_params = {"rand_sigma":0.25, "rand_salt":0.05} #[][][]try and choose decent noise defaults for
    myimage_noise, _ = g6_addNoise(myimage, True, high_noise_params)
    myimage_blur_noise, _ = g6_addNoise(myimage_blur, True, high_noise_params)
    myimage_dither_noise, _ = g6_addNoise(myimage_dither, True, high_noise_params)
    myimage_blur_dither_noise, _ = g6_addNoise(myimage_blur_dither, True, high_noise_params)
    #
    low_noise_params = {"rand_sigma":0.05, "rand_salt":0.02}
    myimage, _ = g6_addNoise(myimage, False, low_noise_params)
    myimage_blur, _ = g6_addNoise(myimage_blur, False, low_noise_params)
    myimage_dither, _ = g6_addNoise(myimage_dither, False, low_noise_params)
    myimage_blur_dither, _ = g6_addNoise(myimage_blur_dither, False, low_noise_params)
    #
    use_stretch = np.random.random() <= 0.95
    if use_stretch:
        stretch_x = (np.random.random()*8+7)/10
        stretch_y = (np.random.random()*8+7)/10
        myimage = stretchImage_byXYscalefactors(myimage, stretch_x, stretch_y)
        myimage_blur = stretchImage_byXYscalefactors(myimage_blur, stretch_x, stretch_y)
        myimage_dither = stretchImage_byXYscalefactors(myimage_dither, stretch_x, stretch_y)
        myimage_blur_dither = stretchImage_byXYscalefactors(myimage_blur_dither, stretch_x, stretch_y)
        myimage_noise = stretchImage_byXYscalefactors(myimage_noise, stretch_x, stretch_y)
        myimage_blur_noise = stretchImage_byXYscalefactors(myimage_blur_noise, stretch_x, stretch_y)
        myimage_dither_noise = stretchImage_byXYscalefactors(myimage_dither_noise, stretch_x, stretch_y)
        myimage_blur_dither_noise = stretchImage_byXYscalefactors(myimage_blur_dither_noise, stretch_x, stretch_y)
    #
    #imageouts = [myimage, myimage_blur, myimage_dither, myimage_blur_dither, myimage_noise, myimage_blur_noise, myimage_dither_noise, myimage_blur_dither_noise]
    #myimage = g8_resizeToModelShape(myimage, model_imagesize, dither)
    myimage = g8_resizeToModelShape(myimage, model_imagesize, False)
    myimage_blur = g8_resizeToModelShape(myimage_blur, model_imagesize, False)
    myimage_dither = g8_resizeToModelShape(myimage_dither, model_imagesize, True)
    myimage_blur_dither = g8_resizeToModelShape(myimage_blur_dither, model_imagesize, True)
    myimage_noise = g8_resizeToModelShape(myimage_noise, model_imagesize, False)
    myimage_blur_noise = g8_resizeToModelShape(myimage_blur_noise, model_imagesize, False)
    myimage_dither_noise = g8_resizeToModelShape(myimage_dither_noise, model_imagesize, True)
    myimage_blur_dither_noise = g8_resizeToModelShape(myimage_blur_dither_noise, model_imagesize, True)
    #DITHER IS VARIABLE
    myimage = g9_modelNormalizeImage(myimage)
    myimage_blur = g9_modelNormalizeImage(myimage_blur)
    myimage_noise = g9_modelNormalizeImage(myimage_noise)
    myimage_blur_noise = g9_modelNormalizeImage(myimage_blur_noise)
    #if not dither:
    #    myimage = g9_modelNormalizeImage(myimage)
    myimage_dither = g10_ditherProc(myimage_dither, model_imagesize)
    myimage_blur_dither = g10_ditherProc(myimage_blur_dither, model_imagesize)
    myimage_dither_noise = g10_ditherProc(myimage_dither_noise, model_imagesize)
    myimage_blur_dither_noise = g10_ditherProc(myimage_blur_dither_noise, model_imagesize)
    #
    xgrad = XGradient(myimage)
    ygrad = YGradient(myimage)
    #imageouts = np.stack((myimage, myimage_blur, myimage_dither, myimage_blur_dither, myimage_noise, myimage_blur_noise, myimage_dither_noise, myimage_blur_dither_noise, xgrad, ygrad))
    imagetuple = tuple(map(recon, [myimage, myimage_blur, myimage_dither, myimage_blur_dither, myimage_noise, myimage_blur_noise, myimage_dither_noise, myimage_blur_dither_noise, xgrad, ygrad]))
    #imageouts = np.stack(imagetuple, axis=0)
    imageouts = np.stack(imagetuple, axis=-1)
    if verbose:
        sshow(imageouts[:, :, 0], "train2_0_lownoise.jpg", False)
        sshow(imageouts[:, :, 1], "train2_1_lownoise_blur.jpg", False)
        sshow(imageouts[:, :, 2], "train2_2_dither.jpg", False)
        sshow(imageouts[:, :, 3], "train2_3_blur_dither.jpg", False)
        sshow(imageouts[:, :, 4], "train2_4_highnoise.jpg", False)
        sshow(imageouts[:, :, 5], "train2_5_blur_highnoise.jpg", False)
        sshow(imageouts[:, :, 6], "train2_6_dither_highnoise_noblur.jpg", False)
        sshow(imageouts[:, :, 7], "train2_7_blur_dither_noise.jpg", False)
        #sshow(imageouts[8], "train2_8_xgrad.jpg", False)
        #sshow(imageouts[9], "train2_9_ygrad.jpg", False)
    return imageouts
def XGradient(myimage):
    H, W = myimage.shape[0:2]
    grad_x = np.repeat([np.arange(W)], H, axis=0)/(W-1)
    return grad_x
def YGradient(myimage):
    H, W = myimage.shape[0:2]
    grad_y = np.repeat(np.arange(H).reshape(H, 1), W, axis=1)/(H-1)
    return grad_y
def g10_ditherProc(myimage, model_imagesize):
    isgray = isGray(myimage)
    if not isgray:
        myimage = fastfloat(grayscaleit(recon(myimage)))
            #0.001 seconds for 224x224x3
    else:
        myimage = fastfloat(recon(myimage))
    #fastfloat(cv2.cvtColor(recon(myimage), cv2.COLOR_BGR2GRAY))
        #same speed
    #myimage = ctypes_ditherVarcoBreak(myimage, dither_lib)
        #0.02 seconds for 224x224
    myimage = ctypes_ditherVarcoBlue(myimage, dither_lib)
        #0.006 seconds for 224x224
    myimage = padImage_toSize(myimage, model_imagesize, model_imagesize, backgroundimage = None, padcolor = [1.0, 1.0, 1.0])
    return myimage
def g1_cropToJustLabel(myimage):
    H, W = myimage.shape[0:2]
    H_start, W_start = int(np.round(35/500 * H)), int(np.round(35/500 * W))
    H_end, W_end = int(np.round(450/500 * H)), int(np.round(440/500 * W))
    return myimage[H_start:H_end, W_start:W_end]
def g5_perpFlipDistort_givenRPYD(myimage, RPYD, cropit = False, keepalpha = True):
    #pitch,roll,yaw,ndist = randomRPYD()
    #roll,pitch,yaw,ndist = randomRPYD()
        #yaw is between 0 and 40 here
        #however, this function also does rotation. It doesn't do flipping, though.
    roll,pitch,yaw,ndist = RPYD
    if myimage.dtype.name != "uint8":
        myimage = recon(myimage)
    mycorners = getBoundaryCorners(myimage, True)
    myimage_perpedandcropped = perspectiveDistort_cropWithAlpha(myimage, mycorners, roll,pitch,yaw,ndist, crop_blackspace = cropit, keep_alpha = keepalpha)
    #print(roll, pitch, yaw, ndist)
    #perspectiveDistort_cropWithAlpha(myimage, mycorners, yaw,pitch,roll,ndist, crop_blackspace = True)
    #flipit = np.random.choice(["noflip", "horizontal", "vertical"], p=[0.98, 0.01, 0.01])
        #2018-05-09-0751-34 it was only flipping 1% of the time? really?
    flipit = np.random.choice(["noflip", "justhorizontal", "justvertical", "both"], p=[0.92, 0.03, 0.03, 0.02])
    if flipit == "justhorizontal":
        myimage = flipImage_horizontal(myimage)
    elif flipit == "justvertical":
        myimage = flipImage_vertical(myimage)
    elif flipit == "both":
        myimage = flipImage_horizontal(flipImage_vertical(myimage))
    myimage = fastfloat(myimage_perpedandcropped)
    return myimage
def g1_shrinkAndGrow_toMakeArtifacts(myimage):
    H, W = myimage.shape[0:2]
    myimage = stretchImage_byXYscalefactors(myimage, 1/4, 1/4)
    myimage = stretchImage_toSize(myimage, (H, W))
    return myimage
##

####2018-04-23-0711-08
###TODO
##[][][]
#generate an image:
#take head-on image: add noise, blur/sharpen (to remove noise?)
#rotate, crop, perspective distort, translate...
#stretch, tweak colors
#what if I always dither at end?
#Oh, one effect is like if there's a finger in front of the object, in focus, and the object is only in the background.

#'''
#myimage = cv2.imread("test.png")
#pixels = fastfloat(myimage[:,:,1].copy())
#pixels_2 = pixels.copy()
preprocess_imagesize = 500
model_imagesize = 250
myimagename = "test.png"
#train_generator("test.png", preprocess_imagesize = 500, model_imagesize = 250)
#dither_VarcoBreak(double** pixels, int rows, int cols, double numcolors)
#dither_lib.dither_VarcoBreak
#'''
def my_test_generator(myimage, preprocess_imagesize = 500, model_imagesize = 250, dither = True, blur = True, use_noise = True, high_noise = False):
    #myimage, _ = loadim(myimagename) #def loadim
    myimage = g0_normalizeAndResizeToManagablePreprocessSize(myimage, preprocess_imagesize)
    if blur:
        myimage = g1_denoiseAndDeblur(myimage)
    if dither:
        myimage = CUCUU(myimage)
    #myimage = g3_tweakColors(myimage)
    #rand_crop = np.random.choice([False, True], p = [0.7, 0.3])
    #myimage = g5_perpFlipDistort(myimage, cropit = rand_crop, keepalpha = True)
    #myimage = g6_padCropTranslate(myimage, rand_crop)
    #myimage = g6_fillBackground_alreadyTransAlphaed(myimage, rand_crop)
    if use_noise:
        if high_noise:
            noise_params = {"rand_sigma":0.25, "rand_salt":0.05}
        else:
            noise_params = {"rand_sigma":0.05, "rand_salt":0.02}
        myimage, _ = g6_addNoise(myimage, high_noise, noise_params)
    #myimage = g7_sometimesStretch(myimage)
    myimage = g8_resizeToModelShape(myimage, model_imagesize, dither)
    if not dither:
        myimage = g9_modelNormalizeImage(myimage)
    if dither:
        myimage = fastfloat(grayscaleit(recon(myimage)))
        myimage = ctypes_ditherVarcoBreak(myimage, dither_lib)
        myimage = padImage_toSize(myimage, model_imagesize, model_imagesize, backgroundimage = None, padcolor = [1.0, 1.0, 1.0])
    return myimage
def my_train_generator(myimage, preprocess_imagesize = 500, model_imagesize = 250, verbose = False, dither = True, blur = True, use_noise = True, high_noise = False):
    ########[][][][][][][][][][]
    ########[][][][][][][][][][]
    ########[][][][][][][][][][]
    #myimage, _ = loadim(myimagename) #def loadim
        #strips alpha and normalizes between 0 and 1.
    if verbose:
        sshow(myimage, "gen_0_input.jpg", False)
    myimage = g0_normalizeAndResizeToManagablePreprocessSize(myimage, preprocess_imagesize)
        #
    ##sshow(myimage, "gen_0_norm.jpg", False)
    #rand_deblur = np.random.choice([None, True], p=[0.95, 0.05])
    #if type(rand_deblur) != type(None):
    if blur:
        myimage = g1_denoiseAndDeblur(myimage) #not sure the best way to do this. median filter radius 5 blurs somewhat, but does seem to get rid of salt/pepper noise.
        if verbose:
            sshow(myimage, "gen_1_denoise.jpg", False)
    #sshow(testo, "znoise_pre.jpg")
    #testo_2 = sshow(cv2.GaussianBlur(testo, (5, 5), 4.0))
    #unsharp_mask(myimage, radius = 9, sigma = 6.0, gain = 0.5, threshold = 0.01)
    if dither:
        myimage = CUCUU(myimage)
        if verbose:
            sshow(myimage, "gen_1_denoiseThenCUCUU.jpg", False)
    myimage = g2_addStickers(myimage)
        #[][][]maybe I should add stickers after the crop? then it's more like having a finger over the thing.
    if verbose:
        sshow(myimage, "gen_2_stickers.jpg", False)
    myimage = g3_tweakColors(myimage)
    if verbose:
        sshow(myimage, "gen_3_colors.jpg", False)
    ###myimage = g4_kernelBlurMaybe(myimage)
        #[][][]not sure how to do this without conducting original research to build a dataset of blur kernels.
    if verbose:
        sshow(myimage, "gen_4_blur.jpg", False)
    rand_crop = np.random.choice([False, True], p = [0.7, 0.3])
    myimage = g5_perpFlipDistort(myimage, cropit = rand_crop, keepalpha = True)
    if verbose:
        sshow(myimage, "gen_5_perped.jpg", False)
    myimage, _ = g6_padCropTranslate(myimage, rand_crop)
    if verbose:
        sshow(myimage, "gen_6_01_padcrop.jpg", False)
    myimage, _ = g6_fillBackground_alreadyTransAlphaed(myimage, rand_crop)
    if verbose:
        sshow(myimage, "gen_6_02_backgroundfill.jpg", False)
    if use_noise:
        myimage, _ = g6_addNoise(myimage, high_noise)
        if verbose:
            sshow(myimage, "gen_6_03_noise.jpg", False)
    myimage = g7_sometimesStretch(myimage)
    if verbose:
        sshow(myimage, "gen_7_stretched.jpg", False)
    myimage = g8_resizeToModelShape(myimage, model_imagesize, dither)
    if verbose:
        sshow(myimage, "gen_8_resized.jpg", False)
    if not dither:
        myimage = g9_modelNormalizeImage(myimage)
            #dither after this returns a bogus result. Don't center if dithering.
        if verbose:
            sshow(myimage, "gen_9_normalized.jpg", False)
    ###here's where I'd dither?
    if dither:
        myimage = fastfloat(grayscaleit(recon(myimage)))
        myimage = ctypes_ditherVarcoBreak(myimage, dither_lib)
            #0.14-0.17 seconds.
        #myimage = ctypes_ditherVarcoBlue(myimage, dither_lib)
            #about the same.
        myimage = padImage_toSize(myimage, model_imagesize, model_imagesize, backgroundimage = None, padcolor = [1.0, 1.0, 1.0])
            #pad before dither creates artifacts in the white padding, so pad after dither.
        if verbose:
            sshow(myimage, "gen_10_dithered.jpg", True)
    return myimage
def g6_addNoise(myimage, high_noise = True, noise_params = None):
    if high_noise:
        sigma_dist = np.array(
        [
            [None, 0.2],
            [0.03, 0.1],
            [0.05, 0.2],
            [0.1, 0.3],
            [0.3, 0.1],
            [0.4, 0.1],
            [0.5, 0]
        ])
    else:
        sigma_dist = np.array(
        [
            [None, 0.3],
            [0.03, 0.5],
            [0.05, 0.2],
            [0.1, 0]
        ])
    fixednoise = type(noise_params) != type(None)
    if not fixednoise:
        rand_sigma = randDistBetweenTwoPoints(sigma_dist)
    else:
        rand_sigma = noise_params["rand_sigma"]
    #at 500x500 and between 0 to 1: 0.03 is kind of minimum perceivable noise, and 0.3 is very blurry. 0.4-0.5 is "way too much.
    if type(rand_sigma) != type(None):
        myimage = add_gaussianNoise(myimage, sigma = rand_sigma)
    if high_noise:
        salt_dist = np.array(
        [
            [None, 0.2],
            [0.0, 0.6],
            [0.05, 0.15],
            [0.1, 0.05],
            [0.2, 0],
        ])
    else:
        salt_dist = np.array(
        [
            [None, 0.4],
            [0.0, 0.6],
            [0.05, 0]
        ])
    if not fixednoise:
        rand_salt = randDistBetweenTwoPoints(salt_dist)
    else:
        rand_salt = noise_params["rand_salt"]
    if type(rand_salt) != type(None):
        myimage = add_saltPepperNoise(myimage, rand_salt)
    noise_params = {"rand_sigma":rand_sigma, "rand_salt":rand_salt}
    return myimage, noise_params
def randDistBetweenTwoPoints(valprobarray_mintomax_firstisnone_dummyprobatend):
    value_range = valprobarray_mintomax_firstisnone_dummyprobatend[:, 0]
    probs = valprobarray_mintomax_firstisnone_dummyprobatend[:, 1].astype(np.double)
    rand_index = np.random.choice(range(len(value_range)-1), p = probs[:-1])
    if rand_index == 0 and type(value_range[0]) == type(None):
        rand_val = value_range[0]
    else:
        rand_val = value_range[rand_index] + np.random.random()*(value_range[rand_index+1] - value_range[rand_index])
    return rand_val
def g6_padCropTranslate(myimage, cropped_perp_image_already, crop_params = None, pad = False):
    if cropped_perp_image_already:
        return myimage, crop_params
    #If the image was perped and not cropped, then there's blackspace around it. That's like a natural photograph. However, it's always head-on 100% of the image. That part isn't realistic.
    #This function here will pad the image and crop (this combination also has the effect of appearing to have translated the image). This way, the image will be in a section of a larger background, or else some of it will be cropped out. This is more realistic.
    #How is this done? Add a random amount of padding on each side; it can be negative, too. I think 70-80% is a good limit for the most to crop on any dimension (left+right or width+height). For maximum padding, I think the image should be at least 1/4 of the photo (maybe 1/9 works, too); in other words, if the image started at 500x500 there was at most 500 padding on each dimension.
    crop_dist = np.array(
    [
        [None, 0],
        [0, 0.36],
        [-0.05, 0.32],
        [-0.1, 0.16],
        [-0.2, 0.08],
        [-0.3, 0.04],
        [-0.4, 0.02],
        [-0.5, 0.01],
        [-0.6, 0.01],
        [-0.7, 0]
    ])
    fixedcrop = type(crop_params) != type(None)
    if not fixedcrop:
        rand_crop_H = randDistBetweenTwoPoints(crop_dist)
        rand_crop_W = randDistBetweenTwoPoints(crop_dist)
        #[][][][][][]don't always do 50% of the maximum. Sometimes limit the range so it won't crop.
        H, W = myimage.shape[0:2]
        #padded_maxH = 2*H
        #padded_maxW = 2*W
            #I could set this after cropping, too. It's smaller that way.
        #padded_minH = int(np.round(H*0.3))
        #padded_minW = int(np.round(W*0.3))
        #crop first
        padded_minH = int(np.round(H*(1+rand_crop_H)))
        padded_minW = int(np.round(W*(1+rand_crop_W)))
        cropmax_H = H - padded_minH
        cropmax_W = W - padded_minW
        topfirst = bool(np.round(np.random.random()))
        leftfirst = bool(np.round(np.random.random()))
        if topfirst:
            crop_top = int(np.round(np.random.random()*cropmax_H))
            cropmax_H -= crop_top
            crop_bottom = int(np.round(np.random.random()*cropmax_H))
        else:
            crop_bottom = int(np.round(np.random.random()*cropmax_H))
            cropmax_H -= crop_bottom
            crop_top = int(np.round(np.random.random()*cropmax_H))
        if leftfirst:
            crop_left = int(np.round(np.random.random()*cropmax_W))
            cropmax_W -= crop_left
            crop_right = int(np.round(np.random.random()*cropmax_W))
        else:
            crop_right = int(np.round(np.random.random()*cropmax_W))
            cropmax_W -= crop_right
            crop_left = int(np.round(np.random.random()*cropmax_W))
            #[][][]not sure about all these randoms
    else:
        crop_top = crop_params["crop_top"]
        crop_bottom = crop_params["crop_bottom"]
        crop_left = crop_params["crop_left"]
        crop_right = crop_params["crop_right"]
    myimage_crop = myimage[noneIfZero(crop_top):noneIfZero(-crop_bottom), noneIfZero(crop_left):noneIfZero(-crop_right)]
    #now pad
    if not fixedcrop:
        H_crop, W_crop = myimage_crop.shape[0:2]
        padded_maxH = 2*H_crop
        padded_maxW = 2*W_crop
        current_H, current_W = myimage_crop.shape[0:2]
        pad_dist = np.array(
        [
            [None, 0.52],
            [0, 0.16],
            [0.1, 0.08],
            [0.5, 0.12],
            [0.8, 0.12],
            [1.0, 0]
        ])
        rand_pad_H = randDistBetweenTwoPoints(pad_dist)
        rand_pad_W = randDistBetweenTwoPoints(pad_dist)
        if type(rand_pad_H) == type(None):
            rand_pad_H = 0
        if type(rand_pad_W) == type(None):
            rand_pad_W = 0
        #padmax_H = padded_maxH - current_H
        padmax_H = (padded_maxH - current_H)*rand_pad_H
        topfirst = bool(np.round(np.random.random()))
        if topfirst:
            pad_top = int(np.round(np.random.random()*padmax_H))
            #pad_top = int(padmax_H)
            padmax_H -= pad_top
            pad_bottom = int(np.round(np.random.random()*padmax_H))
        else:
            pad_bottom = int(np.round(np.random.random()*padmax_H))
            padmax_H -= pad_bottom
            pad_top = int(np.round(np.random.random()*padmax_H))
        padmax_W = (padded_maxW - padded_minW)*rand_pad_W
        leftfirst = bool(np.round(np.random.random()))
        if leftfirst:
            pad_left = int(np.round(np.random.random()*padmax_W))
            padmax_W -= pad_left
            pad_right = int(np.round(np.random.random()*padmax_W))
        else:
            pad_right = int(np.round(np.random.random()*padmax_W))
            padmax_W -= pad_right
            pad_left = int(np.round(np.random.random()*padmax_W))
    else:
        pad_top = crop_params["pad_top"]
        pad_bottom = crop_params["pad_bottom"]
        pad_left = crop_params["pad_left"]
        pad_right = crop_params["pad_right"]
    if pad:
        #myimage_pad = cv2.copyMakeBorder(myimage_crop, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=[0,0,0])
        #myimage_pad = cv2.copyMakeBorder(myimage_crop, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=[0,0,0,0])
        maxval = np.max(myimage_crop)
        myimage_crop = cv2.copyMakeBorder(myimage_crop, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=[maxval,maxval,maxval,0])
    crop_params = {'crop_top':crop_top, 'crop_bottom':crop_bottom, 'crop_left':crop_left, 'crop_right':crop_right, 'pad_top':pad_top, 'pad_bottom':pad_bottom, 'pad_left':pad_left, 'pad_right':pad_right}
    return myimage_crop, crop_params
    
def g6_fillBackground_alreadyTransAlphaed(myimage, cropped_perp_image_already, background_params = None, wasgray = False):
    #cropped_perp_image_already: image was already cropped in the perping step, so there's no point in adding more padding now.
    if cropped_perp_image_already:
        return myimage, background_params
    #generate a random background
    background_dist = np.array(
    [
        [None, 0.5],
        #["solid", 0.5],
        ["solid", 0.3],
        ["image", 0.2]
        #[][][]todo: breakdown types of background images by frequency.
    ])
    fixedbackground = type(background_params) != type(None)
    if not fixedbackground:
        rand_background = np.random.choice(background_dist[:,0], p = background_dist[:,1].astype(np.double))
    else:
        rand_background = background_params["rand_background"]
    if type(rand_background) == type(None):
        myimage = fastfloat(cv2.cvtColor(recon(myimage), cv2.COLOR_BGRA2BGR))
            #0.8603 seconds for 100
        #myimage = mybgratobgr(myimage)
            #1.2 seconds for 100.
        rand_solidcolor = None
        rand_backgroundimagepath = None
    elif rand_background == "solid":
        if not fixedbackground:
            rand_b = np.round(np.random.random()*255).astype(np.uint8)
            rand_g = np.round(np.random.random()*255).astype(np.uint8)
            rand_r = np.round(np.random.random()*255).astype(np.uint8)
            rand_solidcolor = np.ones((1,1,3)).astype(np.uint8)*np.array([rand_b, rand_g, rand_r])
        else:
            rand_solidcolor = background_params["rand_solidcolor"]
        #print(rand_solidcolor)
        myimage = fillBackground_alreadyTransAlphaed(myimage, rand_solidcolor)
        rand_backgroundimagepath = None
    elif rand_background == "image":
        if not fixedbackground:
            rand_backgroundimagepath = getRandomBackgroundImagePath(type = None)
        else:
            rand_backgroundimagepath = background_params["rand_backgroundimagepath"]
        backgroundimage = cv2.imread(rand_backgroundimagepath)
        #print(rand_backgroundimagepath)
        myimage = fillBackground_alreadyTransAlphaed(myimage, backgroundimage)
        rand_solidcolor = None
    #if no background, just deconvert alpha
    #otherwise you can use a solid color or repeat an image under the alpha
    background_params = {"rand_background":rand_background, "rand_solidcolor":rand_solidcolor, "rand_backgroundimagepath":rand_backgroundimagepath}
    if wasgray:
        myimage = fastfloat(cv2.cvtColor(recon(myimage), cv2.COLOR_BGR2GRAY))
    return myimage, background_params
def getRandomBackgroundImagePath(type = None):
    #todo[][][] type: filter background images based on some criteria. like wood, patterned cloths, bright colors, etc.
    infolder = "./backgrounds"
    myfilelist = os.listdir(infolder)
    keepextslist = ["jpg", "JPG", "jpeg", "png", "gif", "bmp"]
    myfilelist = keepExtensions(myfilelist, keepextslist)
    rand_index = np.random.choice(list(range(len(myfilelist))))
    return infolder + "/" + myfilelist[rand_index]
def keepExtensions(myfilelist, keepextslist):
    return list(filter(lambda x: x.split(".")[-1] in keepextslist, myfilelist))
###
def g0_normalizeAndResizeToManagablePreprocessSize(myimage, preprocess_imagesize):
    #it's already normalized between 0 and 1, so just resize it.
    #return stretchImage_toSize(myimage, (preprocess_imagesize, preprocess_imagesize))
    return scale_maxSide_toMinDims(myimage, preprocess_imagesize, preprocess_imagesize)
def g1_denoiseAndDeblur(myimage):
    return fastfloat(cv2.medianBlur(recon(myimage), ksize = 5))
def g2_addStickers(myimage):
    #randomly do between 0 and 2 of these?
    #freq_0 = 0.94 #I feel like there should be more of these...
    num_stickers = np.random.choice([0,1,2], p=[0.88, 0.08, 0.04])
    for i in range(num_stickers):
        myimage = drawASticker(myimage)
    return myimage
#sshow(g3_tweakColors(myimage))
def g3_tweakColors(myimage):
    isgray = isGray(myimage)
    myimage = recon(myimage)
    hsv_dist = np.array(
    [
        [None, 0.93],
        [-120, 0.005],
        [-100, 0.005],
        [-80, 0.01],
        [-60, 0.01],
        [-40, 0.01],
        [-20, 0.01],
        [20, 0.005],
        [30, 0.005],
        [40, 0.0025],
        [50, 0.0025],
        [60, 0.0025],
        [70, 0.0025],
        [80, 0]
    ])
    #rand_hsv_brightness = np.random.choice(hsv_dist[:,0], p = hsv_dist[:,1].astype(np.double))
    rand_hsv_brightness = randDistBetweenTwoPoints(hsv_dist)
    if type(rand_hsv_brightness) != type(None) and not isgray:
        myimage = tweak_brightness_hsv(myimage, bright = rand_hsv_brightness)
    brightness_dist = np.array(
    [
        [None, 0.70],
        #[-0.8, 0.02],
        #[-0.6, 0.04],
        [-0.3, 0.04],
        [-0.2, 0.08],
        [0, 0.08],
        [0.2, 0.10],
        [0.4, 0]
        #[0.6, 0]
    ])
    rand_brightness = randDistBetweenTwoPoints(brightness_dist)
    contrast_dist = np.array(
    [
        [None, 0.86],
        [1.0, 0.02],
        [1.2, 0.02],
        [1.5, 0.02],
        [1.8, 0.02],
        [2.0, 0.02],
        [2.5, 0.02],
        [3.0, 0.02],
        [3.5, 0]
    ])
    rand_contrast = randDistBetweenTwoPoints(contrast_dist)
    #rand_contrast = np.random.choice([None, 1.2, 1.5, 1.8, 2.0, 2.5, 3.0], p = [0.88, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02])
    if type(rand_brightness) == type(None):
        rand_brightness = 0
    if type(rand_contrast) == type(None):
        rand_contrast = 1
    #myimage = brightness_contrast(myimage, brightness = 0.0, contrast = rand_contrast, gamma = 1.0)
    myimage = recon(lighting(fastfloat(myimage), brightness = rand_brightness, contrast = rand_contrast))
    #print("bright", rand_brightness, "contrast", rand_contrast)
    gamma_dist = np.array(
    [
        [None, 0.92],
        [0.3, 0.005],
        [0.4, 0.005],
        [0.6, 0.01],
        [0.8, 0.02],
        [1.0, 0.02],
        [1.2, 0.01],
        [1.5, 0.01],
        [2.0, 0]
    ])
    rand_gamma = randDistBetweenTwoPoints(gamma_dist)
    if type(rand_gamma) != type(None):
        myimage = tweak_gamma(myimage, gamma = rand_gamma)
    saturation_dist = np.array(
    [
        [None, 0.92],
        [-0.7, 0.04],
        [0.0, 0.02],
        [0.4, 0.02],
        [0.7, 0]
    ])
    rand_sat = randDistBetweenTwoPoints(saturation_dist)
    if type(rand_sat) != type(None) and not isgray:
        myimage = tweak_saturation(myimage, sat_jack = rand_sat)
    #print(rand_hsv_brightness, rand_contrast, rand_gamma, rand_sat)
    myimage = fastfloat(myimage)
    return myimage

'''
    tweak_brightness_hsv(myimage, bright = 127)
        -120 to 80 is a decent range on this
    brightness_contrast(myimage, brightness = 0.0, contrast = 1.0, gamma = 1.0)
        contrast:
            negative contrast inverts colors. Cool! Also, it's always the same result when negative, no matter what the -contrast value. ... no, -2.0 is sharper than -1.0.
            My normalization thing (sshow) cancels out low positive values.
            For the most part, contrasts between 0 and 1 get canceled out by the normalization.
            Contrast tweaks happen, so I guess a range between 1 and 3 will catch most.
        brightness:
            this tends to get canceled out by sshow/normalize
    invert_brightness_with_histogram_stretch(myimage)
        what does this even do?
    apply_CLAHE(myimage, cliplimit, tilegridsize = (8,8))
        1.0 or 2.0 cliplimit works
    tweak_gamma(myimage, gamma=1.0)
        0.2 gamma looks like poor lighting
        3.0 looks like bright lighting
    tweak_saturation(myimage, sat_jack = 0.0)
        +0.5 doesn't lose details
        high negative values are like converting to grayscale.
    unsharp_mask(myimage, radius = 9, sigma = 6.0, gain = 0.5, threshold = 0.01)
        0.5 gain looks ok-ish, higher starts to have big halos
    add_saltPepperNoise(myimage, prob = 0.02)
        0.1 is a lotta noise
'''
def g5_perpFlipDistort(myimage, cropit = False, keepalpha = True):
    #pitch,roll,yaw,ndist = randomRPYD()
    roll,pitch,yaw,ndist = randomRPYD()
        #yaw is between 0 and 40 here
        #however, this function also does rotation. It doesn't do flipping, though.
    if myimage.dtype.name != "uint8":
        myimage = recon(myimage)
    mycorners = getBoundaryCorners(myimage, True)
    myimage_perpedandcropped = perspectiveDistort_cropWithAlpha(myimage, mycorners, roll,pitch,yaw,ndist, crop_blackspace = cropit, keep_alpha = keepalpha)
    #print(roll, pitch, yaw, ndist)
    #perspectiveDistort_cropWithAlpha(myimage, mycorners, yaw,pitch,roll,ndist, crop_blackspace = True)
    flipit = np.random.choice(["noflip", "horizontal", "vertical"], p=[0.98, 0.01, 0.01])
    if flipit == "horizontal":
        myimage = flipImage_horizontal(myimage)
    elif flipit == "vertical":
        myimage = flipImage_vertical(myimage)
    myimage = fastfloat(myimage_perpedandcropped)
    return myimage
def g7_sometimesStretch(myimage):
    #if using random algorithm[][][]
    if np.random.random() <= 0.95: #5% stretch rate
        return myimage
    stretch_x = (np.random.random()*8+7)/10
    stretch_y = (np.random.random()*8+7)/10
    #myimage = stretchImage_byXYscalefactors(myimage, stretch_x, stretch_y)
    myimage = stretchImage_byXYscalefactors(myimage, (np.random.random()*8+7)/10, (np.random.random()*8+7)/10)
    #[][][][]how to do this? Usually it would be stretched to some common square or rectangle resolution?
    #####
    return myimage
def g8_resizeToModelShape(myimage, model_imagesize, dither = False):
    size_h = model_imagesize
    size_w = model_imagesize
    myimage = scale_maxSide_toMinDims(myimage, model_imagesize, model_imagesize)
    #[][][]randomize color and backgroundimage here? Or use the same one as from earlier... no, it should probably be straight black or white since that's how it happens when people
    if myimage.dtype == np.uint8:
        padcolor = [255, 255, 255]
    else:
        padcolor = [1.0, 1.0, 1.0]
    if not dither:
        myimage = padImage_toSize(myimage, size_h, size_w, backgroundimage = None, padcolor = padcolor)
            #ruins dither if I pad first
    return myimage
def g9_modelNormalizeImage(myimage, normalize = True):
    myimage = recon(myimage) #[][][]yes? no?
    if not isGray(myimage):
        myimage = grayscaleit(myimage)
    if normalize:
        myimage = datacenter_image(myimage)
    return myimage


######
def drawASticker(myimage):
    myimage = recon(myimage)
    H, W = myimage.shape[0], myimage.shape[1]
    max_height = H/4
    max_width = W/4
    pixels = myimage.copy()
    #https://docs.opencv.org/3.1.0/dc/da5/tutorial_py_drawing_functions.html
    center = (int(np.floor(H*np.random.random())), int(np.floor(W*np.random.random())))
    #radius = (max(25, int(np.floor(max_height*np.random.random()))), max(25, int(np.floor(max_width*np.random.random()))))
    radius = (max(int(H/8), int(np.floor(max_height*np.random.random()))), max(int(W/8), int(np.floor(max_width*np.random.random()))))
    r, g, b = int(np.floor(np.random.random()*255)), int(np.floor(np.random.random()*255)), int(np.floor(np.random.random()*255))
        #works. They had to be ints, not uint8's. Who would have guessed?
    cv2.ellipse(pixels, center, radius, 0, 0, 360, (r,g,b), -1)
    pixels = fastfloat(pixels)
    return pixels
