<h1 align="center">Lab 5 Reflection</h1>
Luca Sambat <br>
DS 4021<br>
10/27/26

### Technical Description
In this lab, we were tasked with implementing an autoencoder using `pytorch`. Specifically, using the `mnist` dataset, using and training an autoencoder to reproduce the digits from the dataset. The reproduced images were then later compared with the original images. I was in charge of tasks 2 and 3, those being data preprocessing and implementation/training of the autoencoder. The images were loaded (using a `DataLoader`) and normalized in step 2, and the autoencoder (skeleton code) was completed in step 3. 

### Positive Critique
I'm mainly proud of my contribution on part 3. Much of what was learned in lecture was covered in the skeleton code of the section, so it wasn't that difficult to understand the implementation. The last section of part 3 was comparison of the autoencoded images to the actual images. This part mattered to me the most because I was able to connect the homework back to the course lecture.

### Negative Critique
I did not do any conceptual questions here (with the exception of 3.3, comparing the autoencoded images with the originals). Taking on some of the conceptual and comparison questions (with `PCA`) may help to build intuition on the possible limitations that autoencoders may have. 