# Photo Scanner Benchmark (tesseract)

| run | photos | read_ok | precision | recall | recall_incl_uncertain | missed_allergens | photos_with_a_miss | mean_word_f1 | mean_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default | 27 | 27 | 0.994 | 0.76 | 0.765 | 108 | 6 | 0.756 | 0.99 |

## Per-Photo Results

| photo | ok | expected | tp | fp | fn | fn_after_uncertain | word_f1 | rotation | seconds | missed |
|---|---|---|---|---|---|---|---|---|---|---|
| syn_0_0.jpg | 1 | 7 | 7 | 0 | 0 | 0 | 0.974 | 0 | 2.42 | - |
| syn_0_1.jpg | 1 | 7 | 7 | 0 | 0 | 0 | 0.974 | 0 | 0.76 | - |
| syn_0_2.jpg | 1 | 7 | 0 | 0 | 7 | 6 | 0.0 | 90 | 1.19 | cocoa,cow_milk,hazelnut,peanut,sesame_seed,wheat |
| syn_0_3.jpg | 1 | 7 | 0 | 0 | 7 | 6 | 0.0 | 0 | 1.21 | cocoa,cow_milk,hazelnut,peanut,sesame_seed,wheat |
| syn_0_4.jpg | 1 | 7 | 7 | 0 | 0 | 0 | 0.974 | 90 | 0.93 | - |
| syn_0_5.jpg | 1 | 7 | 7 | 0 | 0 | 0 | 0.974 | 0 | 0.57 | - |
| syn_0_6.jpg | 1 | 7 | 7 | 0 | 0 | 0 | 0.974 | 0 | 0.66 | - |
| syn_0_7.jpg | 1 | 7 | 7 | 0 | 0 | 0 | 0.974 | 0 | 0.88 | - |
| syn_0_8.jpg | 1 | 7 | 0 | 0 | 7 | 7 | 0.0 | 90 | 2.32 | cocoa,cow_milk,hazelnut,peanut,sesame_seed,soybean,wheat |
| syn_1_0.jpg | 1 | 30 | 30 | 0 | 0 | 0 | 0.973 | 0 | 0.45 | - |
| syn_1_1.jpg | 1 | 30 | 30 | 0 | 0 | 0 | 0.973 | 0 | 0.65 | - |
| syn_1_2.jpg | 1 | 30 | 0 | 1 | 30 | 30 | 0.0 | 90 | 1.17 | anchovy,bass,carp,catfish,celery,chicken_egg,cod,eel,flounder,grouper,haddock,halibut,herring,mackerel,mahi_mahi,mustard_seed,onion,perch,pollock,ray,salmon,sardine,shark,snapper,sole,swordfish,tilapia,tomato,trout,tuna |
| syn_1_3.jpg | 1 | 30 | 0 | 1 | 30 | 30 | 0.0 | 0 | 1.16 | anchovy,bass,carp,catfish,celery,chicken_egg,cod,eel,flounder,grouper,haddock,halibut,herring,mackerel,mahi_mahi,mustard_seed,onion,perch,pollock,ray,salmon,sardine,shark,snapper,sole,swordfish,tilapia,tomato,trout,tuna |
| syn_1_4.jpg | 1 | 30 | 30 | 0 | 0 | 0 | 0.973 | 90 | 0.92 | - |
| syn_1_5.jpg | 1 | 30 | 30 | 0 | 0 | 0 | 0.973 | 0 | 0.53 | - |
| syn_1_6.jpg | 1 | 30 | 30 | 0 | 0 | 0 | 0.973 | 0 | 0.61 | - |
| syn_1_7.jpg | 1 | 30 | 30 | 0 | 0 | 0 | 0.973 | 0 | 0.8 | - |
| syn_1_8.jpg | 1 | 30 | 1 | 0 | 29 | 29 | 0.0 | 90 | 2.37 | anchovy,bass,carp,catfish,celery,chicken_egg,cod,flounder,grouper,haddock,halibut,herring,mackerel,mahi_mahi,mustard_seed,onion,perch,pollock,ray,salmon,sardine,shark,snapper,sole,swordfish,tilapia,tomato,trout,tuna |
| syn_2_0.jpg | 1 | 14 | 14 | 0 | 0 | 0 | 0.97 | 0 | 0.42 | - |
| syn_2_1.jpg | 1 | 14 | 14 | 0 | 0 | 0 | 0.97 | 0 | 0.6 | - |
| syn_2_2.jpg | 1 | 14 | 14 | 0 | 0 | 0 | 0.97 | 270 | 0.78 | - |
| syn_2_3.jpg | 1 | 14 | 14 | 0 | 0 | 0 | 0.97 | 180 | 0.82 | - |
| syn_2_4.jpg | 1 | 14 | 14 | 0 | 0 | 0 | 0.97 | 90 | 0.8 | - |
| syn_2_5.jpg | 1 | 14 | 14 | 0 | 0 | 0 | 0.97 | 0 | 0.46 | - |
| syn_2_6.jpg | 1 | 14 | 14 | 0 | 0 | 0 | 0.97 | 0 | 0.55 | - |
| syn_2_7.jpg | 1 | 14 | 14 | 0 | 0 | 0 | 0.97 | 0 | 0.72 | - |
| syn_2_8.jpg | 1 | 14 | 14 | 0 | 0 | 0 | 0.97 | 270 | 1.85 | - |
