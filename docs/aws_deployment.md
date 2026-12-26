# AWS deployment (ECR + EC2)

These steps run the API and dashboard on one EC2 machine, using images stored in ECR.
They have not been run on a live AWS account.

**Cost:** EC2 and ECR can be charged for. Delete the resources when you finish (step 6).

## 1. What you need

- AWS CLI v2, signed in (`aws configure`), and Docker Desktop on your computer
- A trained model: `python -m src.models.train_final`

## 2. Push the images to ECR (PowerShell, project folder)

Change these values to yours.

```powershell
$REGION = "ap-south-1"
$ACCOUNT = aws sts get-caller-identity --query Account --output text
$REGISTRY = "$ACCOUNT.dkr.ecr.$REGION.amazonaws.com"

aws ecr create-repository --repository-name purchase-intent-api --region $REGION
aws ecr create-repository --repository-name purchase-intent-dashboard --region $REGION
aws ecr get-login-password --region $REGION | docker login --username AWS --password-stdin $REGISTRY

docker build -f docker/Dockerfile.api -t "$REGISTRY/purchase-intent-api:v1" .
docker build -f docker/Dockerfile.dashboard -t "$REGISTRY/purchase-intent-dashboard:v1" .
docker push "$REGISTRY/purchase-intent-api:v1"
docker push "$REGISTRY/purchase-intent-dashboard:v1"
```

## 3. Create the EC2 machine (AWS console)

- Image: Amazon Linux 2023 (x86_64). Type: `t3.small`.
- IAM role: attach the policy `AmazonEC2ContainerRegistryReadOnly`.
- Security group: allow ports 22, 8000 and 8501 from **My IP** only.
  The API has no login, so do not open it to everyone.
- Create and download a key pair (`.pem` file).

## 4. Copy the model to the machine (PowerShell)

The API image does not contain the model. `HOST` is the machine's public address.

```powershell
scp -i key.pem -r models ec2-user@HOST:/home/ec2-user/
ssh -i key.pem ec2-user@HOST
```

## 5. Run the containers (on the EC2 machine)

```bash
sudo dnf install -y docker
sudo systemctl enable --now docker

REGION=ap-south-1
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
REGISTRY=$ACCOUNT.dkr.ecr.$REGION.amazonaws.com
aws ecr get-login-password --region $REGION | sudo docker login --username AWS --password-stdin $REGISTRY

sudo docker network create pi
sudo docker run -d --name api --network pi --restart unless-stopped \
  -p 8000:8000 -v /home/ec2-user/models:/app/models:ro \
  $REGISTRY/purchase-intent-api:v1
sudo docker run -d --name dashboard --network pi --restart unless-stopped \
  -p 8501:8501 -e API_URL=http://api:8000 \
  $REGISTRY/purchase-intent-dashboard:v1
```

Check: `curl http://localhost:8000/health` on the machine, then open `http://HOST:8501`.
If something fails, see `sudo docker logs api` or `sudo docker logs dashboard`.

## 6. Clean up

Terminate the EC2 machine in the console, then delete the image repositories:

```powershell
aws ecr delete-repository --repository-name purchase-intent-api --force --region $REGION
aws ecr delete-repository --repository-name purchase-intent-dashboard --force --region $REGION
```
