# Language selection on one recorded scene

The offline selector returned the expected answer for **10/10 requests**. It selected the visible cup for 5/5 cup requests and left the target empty for 5/5 requests naming absent objects.

The C270 frame shows one brown drinking cup on a shelf. The five negative controls name objects absent from the visible scene. The same image was used for every request. The expected result for each request was set before running inference.

YOLOE-11s prompt-free ran once on the image at a confidence threshold of 0.25. The model exposes 4,585 class entries. The keyword selector received these detector predictions: childs room, clutch bag, cup, exhaust hood, hospital room, humidifier, insulated cup, lip balm, shoe box.

| Request | Expected | Selected | Correct |
| --- | --- | --- | --- |
| Find the cup | cup family | cup | Yes |
| Find my mug | cup family | cup | Yes |
| Find something I can drink from | cup family | cup | Yes |
| I am thirsty | cup family | cup | Yes |
| Find something I can sip from | cup family | cup | Yes |
| Find the scissors | NONE | NONE | Yes |
| Find the keyboard | NONE | NONE | Yes |
| Find the banana | NONE | NONE | Yes |
| Find the book | NONE | NONE | Yes |
| Find the stapler | NONE | NONE | Yes |

This pilot measures five paraphrases and five absence checks in a single layout. Generalization to new objects, other layouts, and optional cloud language selection remains unmeasured.

Source image: `scene-reference.jpg`  
SHA-256: `9128564f97d153954ff33d0a098157563ca5005c06f9ce9bb4e0880e21ede641`
