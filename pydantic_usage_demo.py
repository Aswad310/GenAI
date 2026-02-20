from pydantic import BaseModel, EmailStr, Field
from typing import Optional


class Student(BaseModel):
    name: str = 'Aswad'
    age: Optional[int] = None,
    email: EmailStr
    cgpa: float = Field(gt=0, lt=4.0, default=3.0,
                        description='A decimal value representing the cgpa of the student')


new_student = {'age': '32', 'email': 'abc@gmail.com'}
student = Student(**new_student)

student_dict = student.model_dump()

print(student_dict)
