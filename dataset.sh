# Create a root data directory
mkdir -p vqa_data
cd vqa_data

# -----------------------------
# 1. Download COCO Images
# -----------------------------
echo "Downloading COCO train2014 images..."
wget http://images.cocodataset.org/zips/train2014.zip
unzip -q train2014.zip
rm train2014.zip

echo "Downloading COCO val2014 images..."
wget http://images.cocodataset.org/zips/val2014.zip
unzip -q val2014.zip
rm val2014.zip

echo "Downloading COCO test2015 images..."
wget http://images.cocodataset.org/zips/test2015.zip
unzip -q test2015.zip
rm test2015.zip

# Move images to images/ folder
mkdir -p images
mv train2014 images/
mv val2014 images/
mv test2015 images/

# -----------------------------
# 2. Download VQA Questions
# -----------------------------
echo "Downloading VQA questions..."
wget https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Questions_Train_mscoco.zip
wget https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Questions_Val_mscoco.zip
wget https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Questions_Test_mscoco.zip

unzip -q v2_Questions_Train_mscoco.zip
unzip -q v2_Questions_Val_mscoco.zip
unzip -q v2_Questions_Test_mscoco.zip

rm v2_Questions_Train_mscoco.zip
rm v2_Questions_Val_mscoco.zip
rm v2_Questions_Test_mscoco.zip

mkdir -p questions
mv *.json questions/

# -----------------------------
# 3. Download VQA Annotations
# -----------------------------
echo "Downloading VQA annotations..."
wget https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Annotations_Train_mscoco.zip
wget https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Annotations_Val_mscoco.zip

unzip -q v2_Annotations_Train_mscoco.zip
unzip -q v2_Annotations_Val_mscoco.zip

rm v2_Annotations_Train_mscoco.zip
rm v2_Annotations_Val_mscoco.zip

mkdir -p annotations
mv *.json annotations/