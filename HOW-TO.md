# How to fix a horse coat (super simple version)

## What you need

- A Windows PC
- Minecraft with SWEM Addendum and the Realistic Breeds pack installed
- The coat pack `.zip` you want to fix (for example `DaisybyPickle.zip`)

## 1. Open the fixer

1. Download `swem coat fixer.exe` from this page.
2. Double-click `swem coat fixer.exe`.
3. If Windows says "Windows protected your PC", click **More info**, then **Run anyway**.
4. A small window called **Horse Coat Fixer** opens, and your web browser opens a page called **Horse Coat Fixer** too.

Do not close either one yet.

## 2. Fix the coat pack

1. Find your coat pack `.zip` file in File Explorer.
2. Drag the `.zip` file onto the big box on the browser page that says **Drop coat pack zip files here**.
3. Wait a few seconds.
4. When it finishes, a blue button appears that says **Download** followed by the file name ending in `_fixed.zip`.
5. Click that button. The fixed zip is saved in your **Downloads** folder.

If you have more than one coat pack, drag them all in one at a time. Each one gets its own download button.

## 3. Put the fixed pack into Minecraft

1. Press **Windows key + R** on your keyboard.
2. Type `%appdata%\.minecraft\resourcepacks` and press **Enter**.
3. Copy the `*_fixed.zip` file you downloaded into the folder that opened.
4. Start Minecraft and open **Options** -> **Resource Packs**.
5. Find the fixed pack in the list on the left and click the arrow to move it to the right.
6. Click **Done**.
7. If you are already in a world, press **F3 + T** to reload the packs.

The coat should now look right on your horse.

## If you want to spawn the horse

For Rocky Pebble, paste this in chat:

```
/summon swemaddendum:knabstrupper ~ ~ ~ {Texture:"template/knabstrupper/knabstrupper_rocky.png"}
```

For Daisy, paste this in chat:

```
/summon swemaddendum:mustang ~ ~ ~ {Texture:"template/mustang/mustang_daisy.png"}
```

## When you are done

Click **Close app** on the browser page, or **Quit** in the small window.

## Common problems

**It says "No SWEM Addendum coats found"**
You dropped the wrong zip. It needs to be a horse coat pack that has an `assets/template` folder inside it, not Minecraft itself or a mod zip.

**It says the coat is already fixed**
That pack was already fixed before. Nothing else needs doing.

**The horse's shape looks weird, not the colour**
The colour texture is fine. The shape comes from the Realistic Breeds model pack, not this fixer.

**The download button does not appear**
Wait a few more seconds. If it still does not show up, check that the browser page is still open and that the small window is still running, then drop the zip again.
