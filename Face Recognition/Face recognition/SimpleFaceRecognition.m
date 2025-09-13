clc;
clear;
close all;

n = 3;

for i =1:n
    str = ['s0',int2str(i)];
    ds1 = imageDatastore(['photos\',str],'IncludeSubfolders',true,'LabelSource','foldernames');
    cropandsave(ds1,str);
end
 im = imageDatastore('croppedfaces','IncludeSubfolders',true,'LabelSource','foldernames');
 im.ReadFcn = @(loc)imresize(imread(loc),[227,227]);
 [Train ,Test] = splitEachLabel(im,0.8,'randomized');
 fc = fullyConnectedLayer(n);
 net = alexnet;
 ly = net.Layers;
 ly(23) = fc;
 cl = classificationLayer;
 ly(25) = cl; 
 learning_rate = 0.00001;
 opts = trainingOptions("rmsprop","InitialLearnRate",learning_rate,'MaxEpochs',5,'MiniBatchSize',64);
 [newnet,info] = trainNetwork(Train, ly, opts);
 [predict,scores] = classify(newnet,Test);
 names = Test.Labels;
 pred = (predict==names);
 s = size(pred);
 acc = sum(pred)/s(1);
 fprintf('The accuracy of the test set is %f %% \n',acc*100);


 
% Test a new Image
img = imread('Towfik2.jpg');
[img,face] = cropface(img);
if face == 1
  img = imresize(img,[227 227]);
  predict = classify(newnet,img);
end
nameofs01 = 'rayhan';
nameofs02 = 'surid';
nameofs03 = 'towfik';
if predict=='s01'
  fprintf('The face detected is %s',nameofs01);
elseif  predict=='s02'
  fprintf('The face detected is %s',nameofs02);
elseif  predict=='s03'
  fprintf('The face detected is %s',nameofs03);
end	 
 %[predict,score] = classify(newnet,img); 




