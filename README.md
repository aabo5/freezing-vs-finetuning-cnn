# Freezing versus Fine-Tuning a Pretrained CNN

Pet breed classification with VGG16 on a small part of the Oxford-IIIT Pet dataset.

This repo contains a course project comparing four ways to train the same VGG16 network on a small dataset. We measured accuracy, loss, training time and how much the pretrained weights changed.

## What this project is about

Training a large CNN from zero needs a lot of images. We only have a small dataset, so training VGG16 from random weights is difficult.

Transfer learning helps here. Instead of starting from random weights, we start from a VGG16 that was already trained on ImageNet. We can keep those layers frozen and train only the classifier, or we can update some of the pretrained layers slowly on our pet images.

Our main question is if training the classifier first protects the pretrained features during fine-tuning. To answer this we compared Gradual fine-tuning with Direct fine-tuning. In Gradual the classifier is trained first and only then do we update the pretrained blocks. In Direct the blocks are updated from the start while the classifier is still random.

## Dataset

We downloaded the Oxford-IIIT Pet dataset from Kaggle. The full folder has 7,394 photos.

For this project we selected six breeds only. Three cats: Persian, Siamese, Bengal. Three dogs: beagle, pug, boxer. Each breed has 200 photos, so our subset has 1,200 photos.

We checked the selected photos before training. All of them are RGB colour images and none was broken. The photos have different sizes, so we resized all of them to 224 by 224 by 3. This is the input size VGG16 was trained on for ImageNet.

We also applied the VGG16 preprocessing. It changes RGB to BGR and subtracts the ImageNet mean of each colour channel. We used the same preprocessing for all four methods so the comparison is fair.

We split the data into three parts. Training is 60 percent with 720 photos. Validation is 20 percent with 240 photos. Test is 20 percent with 240 photos. The split is stratified, so each part has the same number of photos from each breed. The test set is used only at the end. Early stopping uses the validation set.

The label comes from the file name. For example a file named Siamese_67.jpg belongs to the Siamese class. We changed the breed names to numbers 0 to 5 with an encoder and then to one-hot vectors for the categorical cross-entropy loss.

![Sample photos from the six breeds](figures/fig01_samples.png)

Figure 1: One sample photo from each of the six breeds. Top row: Persian, Siamese, Bengal. Bottom row: beagle, pug, boxer. The photos show the kind of variation in the dataset, for example different poses, backgrounds and lighting.

![Class distribution of the selected subset](figures/fig02_classdist.png)

Figure 2: Class distribution of the selected subset. Each breed has 200 photos, so the classes are perfectly balanced. Balanced classes mean test accuracy is a fair metric for comparing the methods.

## Model

All four methods use exactly the same network. The only difference is the starting weights and which layers are allowed to train.

We built VGG16 ourselves in code instead of using the ready model directly. The reason is fairness. If the networks were different, the comparison would not be fair.

The convolutional base has 13 convolution layers in 5 blocks. Blocks 1 and 2 have 2 layers each. Blocks 3, 4 and 5 have 3 layers each. All filters are 3 by 3 with padding same and ReLU activation.

After each block there is max pooling with size 2 by 2. The image size goes from 224 to 112 to 56 to 28 to 14 and then to 7.

The number of filters is 64, 128, 256, 512, 512 for the five blocks.

After Block 5 we used global average pooling. It turns the 7 by 7 by 512 output into 512 numbers. This uses much fewer parameters than a flatten layer. Then we added a dense layer with 128 units and a final dense layer with 6 units and softmax for the six breeds.

The whole network has 14,781,126 parameters. For the pretrained methods we copied the ImageNet weights layer by layer. The ImageNet classifier with 1,000 classes was not used.

## Training methods

All methods use the same optimizer, batch size, early stopping rule and random seed so the comparison is fair.

- Optimizer: Adam
- Loss: categorical cross-entropy
- Batch size: 32
- Seed: 42 for every method
- Early stopping: validation loss, patience 5, restore best weights
- Learning rate for the classifier and for Scratch: 0.0001
- Learning rate for fine-tuning pretrained layers: 0.00001, which is ten times smaller
- Max epochs: 50 per normal run, and 20 per extra Gradual stage

The four methods are:

Scratch. All weights start random and all 14,781,126 parameters train only on our photos. This shows what happens without transfer learning.

Freezing. We copy the ImageNet weights into all convolution layers and lock them. Only the classifier trains. That is 66,438 parameters.

Gradual fine-tuning. Step 1 trains the classifier first while the convolution layers are locked. This is the same as Freezing. Step 2 unfreezes Block 5 and trains it together with the classifier using the small learning rate. At this point there are 7,145,862 trainable parameters. Step 3 also unfreezes Block 4. The final number is 13,045,638 trainable parameters. We unfreeze only the last blocks because they contain high-level features that are specific to ImageNet. Blocks 1 to 3 stay frozen because edges, colours and textures are general.

Direct fine-tuning. This is the control experiment. It ends with the same trainable layers as Gradual and uses the same learning rate, but Block 4 and Block 5 are unfrozen from the start while the classifier is still random. The only difference between Gradual and Direct is whether the classifier was trained first.

## How to run the notebook

The main work is in notebooks/CNN_Freezing_vs_FineTuning.ipynb. It runs from top to bottom in order.

You need Python 3.10 or newer and a GPU is strongly recommended. On CPU the full notebook will be very slow. In Google Colab choose a T4 GPU runtime. The whole notebook takes about 1 to 1.5 hours on a GPU.

Steps:

1. Install the packages with pip install -r requirements.txt
2. Open the notebook and run all cells from top to bottom. Do not skip cells, because later cells use variables from earlier cells.
3. The notebook downloads the dataset automatically with kagglehub at the start.
4. Results are printed in the notebook and also saved as CSV files. The saved copy of the results is already in the results folder in this repo.

The notebook saves these files when it runs: vgg16_scratch.keras, vgg16_frozen.keras, vgg16_gradual_block5.keras, vgg16_gradual_block4_block5.keras, vgg16_direct.keras, results_full_dataset.csv, weight_drift.csv and sensitivity_results.csv. Model files are large, so they are not kept in git. You can train them again with the notebook.

## Results

Main results on the full training set with 720 training photos:

| Method | Test accuracy | Test loss | Training time | Epochs |
| --- | --- | --- | --- | --- |
| Scratch | 52.08% | 1.28 | 396.09 s | 24 |
| Freezing | 93.33% | 0.19 | 211.38 s | 50 |
| Gradual Block 5 only | 95.00% | 0.17 | 312.34 s | 70 |
| Gradual Block 5 and Block 4 | 94.17% | 0.25 | 361.70 s | 76 |
| Direct | 87.92% | 0.41 | 194.59 s | 30 |

Note on the two Gradual numbers. 95.00% is the result after Block 5 only. 94.17% is the final model after also opening Block 4. The difference is only 2 test photos out of 240.

The bar charts show the same results in a different way. The chart uses the final Gradual model, so it shows 94.2% and 362 seconds. Freezing is fast because only 66,438 parameters train and no gradients are needed for the convolution layers. Gradual takes the longest total time among the pretrained methods because it has three stages.

![Test accuracy and training time](figures/fig03_test_accuracy_time.png)

Figure 3: Test accuracy (left) and training time (right) for the four methods on 720 training photos. Grey is Scratch, blue is Freezing, green is Gradual final model, orange is Direct. Accuracy jumps from 52.08% for Scratch to above 93% for Freezing and Gradual. Direct is lower at 87.92%. Training time is longest for Scratch in a single run and for Gradual in total because Gradual has three stages.

The training curves show how each method learns over epochs. Scratch learns slowly and noisily and starts to overfit, which means the gap between training accuracy and validation accuracy grows. The pretrained methods learn very fast in the first few epochs. In the Gradual curve the dashed lines show where Block 5 and Block 4 were unlocked.

![Training and validation accuracy curves](figures/fig04_training_curves.png)

Figure 4: Training accuracy (blue line) and validation accuracy (red line) for the four methods. Top left is Scratch. Top right is Freezing. Bottom left is Gradual with dashed lines where Block 5 and Block 4 were unlocked. Bottom right is Direct. Scratch stays low and uneven. The three pretrained methods reach high validation accuracy quickly because they start from ImageNet features.

Confusion matrices show which breeds are mixed up on the test set. Scratch makes many mistakes. For example it gets only 13 of 40 beagles and 14 of 40 boxers correct. Gradual final gets all 40 Bengals correct. Its weakest class is boxer with 31 of 40 correct, and 8 boxers are predicted as beagle.

![Confusion matrices on the test set](figures/fig05_confusion_matrices.png)

Figure 5: Confusion matrices on the test set with 40 photos per breed. Rows are the true breed and columns are the predicted breed. The dark diagonal cells are correct predictions. Scratch has many off-diagonal mistakes. Freezing, Gradual and Direct are much cleaner. Gradual has one clear weakness, boxers predicted as beagles.

Classification report for the final Gradual model on the test set:

| Breed | Precision | Recall | F1 score |
| --- | --- | --- | --- |
| Bengal | 0.98 | 1.00 | 0.99 |
| Persian | 1.00 | 0.97 | 0.99 |
| Siamese | 0.95 | 0.97 | 0.96 |
| beagle | 0.83 | 0.97 | 0.90 |
| boxer | 0.91 | 0.78 | 0.84 |
| pug | 1.00 | 0.95 | 0.97 |

Overall accuracy is 0.94. Bengal and Persian are the best classes. Boxer is the weakest.

## Does training the classifier first protect the features?

We measured weight drift for each pretrained convolution layer. Drift is the size of the change from the ImageNet weights divided by the size of the ImageNet weights, multiplied by 100 to give a percentage. Lower drift means the pretrained features changed only a little.

Freezing has 0 percent drift everywhere because its weights never change. Blocks 1 to 3 also have 0 percent for Gradual and Direct because they were never trained. This check confirms that freezing worked correctly.

For Blocks 4 and 5, Gradual drifts less than Direct in every layer. The average drift is 0.7935 percent for Gradual and 1.4943 percent for Direct. In other words Direct changed the pretrained weights about twice as much.

![Weight drift for Blocks 4 and 5](figures/fig06_weight_drift.png)

Figure 6: Relative weight drift of Block 4 and Block 5. Blue bars are Gradual where the classifier was trained first. Orange bars are Direct where the classifier started random. Direct moved more in every layer. Block 4 layers changed least under Gradual because they were opened last and for the shortest time. Block 5 layers changed most in both methods.

We also compared validation loss during joint training, when the classifier and the unfrozen blocks train together. After the first joint epoch, Gradual validation loss is 0.2643 while Direct starts at 1.001 because its classifier is still random. The best validation loss is 0.1953 for Gradual and 0.2811 for Direct. Gradual has a short spike up to 0.964 when Block 4 is first unlocked, but it recovers quickly.

![Validation loss during joint training](figures/fig07_validation_loss.png)

Figure 7: Validation loss during joint training. Green is Gradual where the classifier was trained first. Orange is Direct where the classifier started random. Direct starts high at 1.001 and settles near 0.28. Gradual starts low at 0.2643 and settles near 0.20. The green spike is the moment Block 4 is unlocked in Gradual.

Together with the test accuracies, Gradual 94.17 percent versus Direct 87.92 percent, this shows that training the classifier first protects the pretrained features.

## Sensitivity to training set size

We repeated all four methods with 60 training photos (10 per breed) and 300 training photos (50 per breed), in addition to the full 720 photos. The validation and test sets stayed the same. Accuracy in percent:

| Method | 60 photos | 300 photos | 720 photos |
| --- | --- | --- | --- |
| Scratch | 24.17 | 33.33 | 52.08 |
| Freezing | 63.75 | 88.75 | 93.33 |
| Gradual | 77.92 | 91.25 | 94.17 |
| Direct | 52.50 | 80.00 | 87.92 |

Gradual loses the least accuracy when data becomes small. From 720 to 60 photos it drops by 16.25 points, while Direct drops by 35.42 points. Drift is also lower for Gradual at every size. At 60 photos it is 0.45 percent versus 1.11 percent for Direct. At 300 photos it is 0.53 percent versus 1.26 percent. At 720 photos it is 0.79 percent versus 1.49 percent.

![Accuracy, time and drift against training set size](figures/fig08_sensitivity.png)

Figure 8: Sensitivity to training set size. Left plot is test accuracy against the number of training photos. Middle plot is training time. Right plot is average weight drift of Blocks 4 and 5 for Gradual and Direct. Gradual stays on top for accuracy at every size and Direct always has higher drift. Training time grows with more photos for every method.

## Discussion

Why Scratch was weak. Scratch has to learn everything from 720 photos, including edges, textures, fur patterns and faces. That is too much for such a small dataset. VGG16 also has no batch normalisation layers, so a deep plain network learns slowly from random weights. The low result is expected and it shows why transfer learning is useful for small datasets.

Why Freezing worked well. Freezing reuses filters learned from about 1.2 million ImageNet photos. Only the small classifier trains, so there are only 66,438 parameters to learn from 720 photos. Few parameters and strong pretrained features are a good match.

Why Gradual was slightly better. In Gradual the classifier is already trained when Block 5 starts to learn. The errors are small, so the updates are small and gentle. Block 5 can adapt its high-level features to pet breeds without destroying what ImageNet taught it. Opening Block 4 adds about 5.9 million more trainable parameters, which is a lot for 720 photos, so the extra gain becomes small. On a larger dataset opening Block 4 might help more.

Why Direct was worse. Direct unlocks Block 4 and Block 5 while the classifier is still random. At the start the predictions are mostly wrong and the loss is large. The gradients push large updates into the pretrained layers. The small fine-tuning learning rate reduced the damage but did not remove it.

Practical advice. For a small image dataset, freeze the pretrained network or use gradual fine-tuning. Do not update pretrained layers together with a random classifier. If time is short, Freezing is a strong and simple first choice. If a little extra accuracy and robustness are needed, gradual fine-tuning is worth the extra stages.

## Limitations and future work

This project uses only six breeds from one dataset subset, so the results may be different on other datasets. We used one random seed, number 42, so we cannot report variation between runs. We did not use data augmentation or dropout, which could improve the results. The test set has only 240 photos, so one photo is about 0.42 percent of accuracy. Small differences of a few photos should not be taken too seriously.

Future work could repeat the experiments with several seeds, add data augmentation, test on all 37 breeds, and compare other pretrained networks such as ResNet. It would also be useful to try different learning rates for the fine-tuning stages.

## Conclusion

Pretrained methods are much better than training from zero on small data. Scratch reached 52.08 percent, while Freezing reached 93.33 percent and Gradual reached 94.17 percent, with 95.00 percent after Block 5 only.

Training the classifier first protects the pretrained features. Gradual changed Blocks 4 and 5 by 0.7935 percent on average, while Direct changed them by 1.4943 percent. Gradual also had lower validation loss during joint training and higher test accuracy.

Gradual fine-tuning is the most robust method with very little data. With only 60 training photos it still reached 77.92 percent, compared with 63.75 percent for Freezing, 52.50 percent for Direct and 24.17 percent for Scratch.

In short, freezing is already a strong method for small datasets. Gradual fine-tuning adds a small accuracy gain on the full training set and a clear gain when data is very scarce. Direct fine-tuning shows that the order of training matters. Unlocking pretrained layers too early, with a random classifier, damages useful features.

## Repo structure

- notebooks/CNN_Freezing_vs_FineTuning.ipynb : the full notebook with all experiments
- figures/ : sample photos and all charts from the notebook
- results/ : CSV files with the numbers from the notebook
- report/ : the written report in docx and pdf, and the presentation slides

## Files in this repo

- report/Freezing_vs_FineTuning_VGG16_Report.docx : written report, editable version
- report/Freezing_vs_FineTuning_VGG16_Report.pdf : same report as PDF for reading or printing
- report/Freezing_vs_FineTuning_Presentation.pptx : slides for presenting the project, about 10 minutes, with speaker notes and timings in Presenter View

Figures:

- fig01_samples.png: one sample photo from each breed
- fig02_classdist.png: class distribution, 200 photos per breed
- fig03_test_accuracy_time.png: test accuracy and training time bars
- fig04_training_curves.png: training and validation accuracy curves
- fig05_confusion_matrices.png: confusion matrices on the test set
- fig06_weight_drift.png: weight drift for Blocks 4 and 5
- fig07_validation_loss.png: validation loss during joint training
- fig08_sensitivity.png: accuracy, time and drift against training set size

Results:

- results/results_full_dataset.csv : main results on 720 training photos
- results/weight_drift.csv : drift per layer for Freezing, Gradual and Direct
- results/sensitivity_results.csv : results for 60, 300 and 720 training photos

## References

[1] Parkhi, O. M., Vedaldi, A., Zisserman, A. and Jawahar, C. V. (2012). Cats and Dogs. IEEE Conference on Computer Vision and Pattern Recognition Workshops. Dataset page: https://www.robots.ox.ac.uk/~vgg/data/pets/

[2] Kaggle, tanlikesmath. The Oxford-IIIT Pet Dataset. https://www.kaggle.com/datasets/tanlikesmath/the-oxfordiiit-pet-dataset

[3] Simonyan, K. and Zisserman, A. (2015). Very Deep Convolutional Networks for Large-Scale Image Recognition. International Conference on Learning Representations.

[4] Deng, J., Dong, W., Socher, R., Li, L. J., Li, K. and Fei-Fei, L. (2009). ImageNet: A Large-Scale Hierarchical Image Database. IEEE Conference on Computer Vision and Pattern Recognition.

[5] Howard, J. and Ruder, S. (2018). Universal Language Model Fine-Tuning for Text Classification. Annual Meeting of the Association for Computational Linguistics.

[6] Thakur, R. Beginner's Guide to VGG16 Implementation in Keras. Built In. https://builtin.com/machine-learning/vgg16

[7] OpenAI ChatGPT. Conversation on freezing versus fine-tuning VGG16, shared link used as a writing and checking aid. https://chatgpt.com/share/6b180b33-73bc-83ed-887a-3820fe7c4d09
