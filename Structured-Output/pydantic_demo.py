from pydantic import BaseModel, EmailStr, Field
from typing import Optional

class Student(BaseModel):
    name : str = "Alok"
    age : Optional[int] = None
    email : EmailStr
    cgpa: float = Field(gt=0, lt=10, default=5, description='A decimal value representing the cgpa of the student')
    

# new_student = {'age' : 21}
new_student = {'age' : '21','email':'abc@gmail.com'} # Type-Corcing

student = Student(**new_student)
print(student)
print(student.name)
print(type(student))
student_dict = dict(student)

print(student_dict['age'])

student_json = student.model_dump_json()
print(student_json)