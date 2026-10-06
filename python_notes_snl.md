# Python setup
  
Paul Chao  
updated: March 26, 2026  
  
### Key Resources:  
* Proxy: [https://wiki.sandia.gov/x/8o_NDQ](https://wiki.sandia.gov/x/8o_NDQ)  
* Uv: [https://wiki.sandia.gov/x/AhcQeQ](https://wiki.sandia.gov/x/AhcQeQ)  
* Python: [https://wiki.sandia.gov/x/PgqHVg](https://wiki.sandia.gov/x/PgqHVg)   

### Setting up at Sandia:  
* Download and install vscode (++[https://code.visualstudio.com)](https://code.visualstudio.com/)++   
* python  
* pip (Python Package Index (*PyPI*), [pypi.org](http://pypi.org))  
* on SRN, add the following: --trusted-host pypi.python.org --trusted-host pypi.org --trusted-host files.pythonhosted.org
* gitlab  
  
  
### python (3.11.x)  
```
python --version

```

### pip  
1. Open %APPDATA% in Explorer (C:\Users\yourusername\AppData\Roaming\)  
2. Create new folder named "pip" (if it already exists, don't worry about it)  
3. Create a new text file in that folder named "pip.ini" (do NOT add a .txt extension, you may need to right-click, go into properties, and ensure it doesn't have .txt extension")  
4. Open the file in Notepad (or your preferred editor)  
5. Add the content from the code block below, then save the file and close the editor  
```
[global]
index = https://nexus.web.sandia.gov/repository/pypi-group/pypi
index-url = https://nexus.web.sandia.gov/repository/pypi-group/simple

```
