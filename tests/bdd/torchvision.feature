Feature: Torchvision core lessons
  As a vision practitioner
  I want offline lessons for transforms, models and transfer learning
  So that I can practice without dataset downloads

  Scenario: Transfer-learned head beats chance on synthetic shapes
    Given circle-vs-square synthetic images
    When I freeze the backbone and train only the head
    Then held-out accuracy exceeds 0.8

  Scenario: Model output contract
    Given a resnet18 with random initialisation
    When I run a 64x64 batch through it
    Then I get 1000 logits per image
